"""Phase 6: the detector suite, a validation-weighted ensemble and the final test table.

Detectors (all fitted on the fit window, labels used only to score):

* ``isolation_forest``, ``lof``, ``ecod``, ``copod``, ``autoencoder``: on the 26
  Phase 4 features (the set selected on validation in Phase 4).
* ``graph_link_anomaly``: the Phase 5 explainable link-anomaly score.
* ``tabular_best_feature``: distinct source computers, the strongest single
  feature so far, kept as the bar every model has to clear.

Ensembles, both rank averages of within-day percentile ranks:

* ``ensemble_equal``: the six spec detectors with equal weights. No tuning.
* ``ensemble_validated``: weights for all seven from a fixed grid, chosen by
  mean validation PR-AUC over seeds; at least two members must have weight.
  Ties go to fewer members. The test window plays no part in the choice.

Every method, including those that do not help, is reported on the test
window with intervals and a paired difference against the Isolation Forest.
"""

import itertools
import json
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from sentinelgraph import __version__
from sentinelgraph.config.settings import DetectorsConfig, Settings
from sentinelgraph.evaluation.ablation import _portable_path, _round
from sentinelgraph.evaluation.comparison import _clean, plot_pr_curves, render_markdown
from sentinelgraph.evaluation.graph_compare import (
    BEST_TABULAR_FEATURE,
    LINK_SCORE,
    load_joined_features,
)
from sentinelgraph.evaluation.harness import (
    EVAL_SPLITS,
    EvaluationRun,
    _in_days,
    _split_data,
    evaluate_detectors,
    paired_difference,
)
from sentinelgraph.evaluation.ranking import SortedRanking, average_precision
from sentinelgraph.features.daily import FEATURE_COLUMNS
from sentinelgraph.labels.redteam import load_redteam_parquet, user_day_labels
from sentinelgraph.models.baselines import (
    ColumnRanking,
    Detector,
    IsolationForestRanking,
    RandomRanking,
)
from sentinelgraph.models.detectors import (
    AutoencoderRanking,
    CachedDetector,
    COPODRanking,
    ECODRanking,
    LOFRanking,
)
from sentinelgraph.models.ensemble import RankAverage, day_ranks
from sentinelgraph.utils.logging_utils import fields, get_logger
from sentinelgraph.utils.run_info import PeakMemory, git_commit

logger = get_logger(__name__)

SPEC_DETECTORS = [
    "isolation_forest",
    "lof",
    "ecod",
    "copod",
    "autoencoder",
    "graph_link_anomaly",
]
POOL = [*SPEC_DETECTORS, "tabular_best_feature"]
ENSEMBLES = ["ensemble_equal", "ensemble_validated"]
METHODS = ["random", *POOL, *ENSEMBLES]
REFERENCE = "isolation_forest"
# The strongest single feature so far: the bar a model has to clear.
BAR = "tabular_best_feature"
PLOT_METHODS = ["isolation_forest", "lof", "ecod", "autoencoder", "tabular_best_feature"]
PLOT_METHODS += ["ensemble_validated"]


def suite_members(
    cfg: DetectorsConfig, contamination: float = 0.02, n_estimators: int = 200
) -> dict[str, CachedDetector]:
    """The pool, each wrapped so ensembles reuse its fitted models and scores."""
    features = list(FEATURE_COLUMNS)
    members: list[Detector] = [
        IsolationForestRanking(features, contamination, n_estimators, name="isolation_forest"),
        LOFRanking(features, cfg.lof_neighbors, cfg.max_fit_rows),
        ECODRanking(features),
        COPODRanking(features),
        AutoencoderRanking(
            features, cfg.autoencoder_hidden, cfg.autoencoder_max_iter, cfg.max_fit_rows
        ),
        ColumnRanking("graph_link_anomaly", LINK_SCORE),
        ColumnRanking("tabular_best_feature", BEST_TABULAR_FEATURE),
    ]
    return {m.name: CachedDetector(m) for m in members}


def weight_grid(n: int, grid: Sequence[float], min_members: int) -> np.ndarray:
    """Every weight vector from ``grid`` with at least ``min_members`` positive entries.

    Vectors that are multiples of each other give the same ranking, so only the
    first (smallest) of each is kept. Order: fewer members first.
    """
    seen: set[tuple[float, ...]] = set()
    out = []
    for combo in itertools.product(sorted(set(grid)), repeat=n):
        w = np.asarray(combo, dtype=float)
        if (w > 0).sum() < min_members:
            continue
        key = tuple(np.round(w / w.sum(), 9))
        if key not in seen:
            seen.add(key)
            out.append(w)
    out.sort(key=lambda w: (int((w > 0).sum()), float(w.sum())))
    return np.array(out)


def select_weights(
    members: dict[str, CachedDetector],
    features: pd.DataFrame,
    labels: pd.DataFrame,
    settings: Settings,
) -> dict[str, Any]:
    """Choose ensemble weights by mean validation PR-AUC over seeds.

    Only fit-window rows are used to fit and only validation rows to score;
    the test window is not touched.
    """
    ev, cfg = settings.evaluation, settings.detectors
    names = list(members)
    fit_rows = features[_in_days(features, ev.splits["fit"])].reset_index(drop=True)
    val = _split_data("validate", features, labels, ev)
    grid = weight_grid(len(names), cfg.ensemble_weight_grid, cfg.ensemble_min_members)
    normalised = (grid / grid.sum(axis=1, keepdims=True)).T.astype(np.float32)
    pr_auc = np.zeros((len(ev.seeds), len(grid)))
    for s, seed in enumerate(ev.seeds):
        ranks = np.column_stack(
            [day_ranks(members[n].fit(fit_rows, seed).score(val.rows), val.day) for n in names]
        ).astype(np.float32)
        for start in range(0, len(grid), 256):
            block = ranks @ normalised[:, start : start + 256]
            for j in range(block.shape[1]):
                ranking = SortedRanking.from_scores(block[:, j].astype(float), val.y)
                pr_auc[s, start + j] = average_precision(ranking)
    mean = pr_auc.mean(axis=0)
    # argmax keeps the first maximum: grid order puts fewer members first.
    best = int(np.argmax(mean))
    order = np.argsort(-mean, kind="stable")[:10]
    return {
        "members": names,
        "weights": dict(zip(names, grid[best].tolist(), strict=True)),
        "validation_pr_auc": float(mean[best]),
        "validation_pr_auc_std": float(pr_auc[:, best].std()),
        "candidates": len(grid),
        "grid": list(cfg.ensemble_weight_grid),
        "min_members": cfg.ensemble_min_members,
        "top": [
            {
                "weights": dict(zip(names, grid[i].tolist(), strict=True)),
                "validation_pr_auc": float(mean[i]),
            }
            for i in order
        ],
    }


def suite_detectors(
    members: dict[str, CachedDetector], weights: dict[str, float]
) -> list[Detector]:
    """Every method of the final table, in report order."""
    spec = [members[n] for n in SPEC_DETECTORS]
    return [
        RandomRanking(),
        *members.values(),
        RankAverage("ensemble_equal", spec),
        RankAverage("ensemble_validated", list(members.values()), [weights[n] for n in members]),
    ]


def _delta(d: dict[str, Any]) -> str:
    text = f"{d['delta_pr_auc']:+.4f}"
    if "ci" in d:
        text += f" [{d['ci'][0]:+.4f}, {d['ci'][1]:+.4f}]"
    return text


def final_table(run: EvaluationRun, confidence: float) -> list[dict[str, Any]]:
    """Test-window results of every method, paired against the reference and the bar."""
    rows = []
    for name in METHODS:
        test = run.results["methods"][name]["test"]
        diff = (
            None
            if name == REFERENCE
            else paired_difference(run, "test", name, REFERENCE, confidence)
        )
        bar = None if name == BAR else paired_difference(run, "test", name, BAR, confidence)
        rows.append(
            {
                "method": name,
                "pr_auc": test["pr_auc"],
                "roc_auc": test["roc_auc"]["mean"],
                "recall_at_50": test["recall_at_50"]["mean"],
                "users_caught_at_50": test["users_caught_at_50"]["mean"],
                "vs_reference": diff,
                "vs_bar": bar,
                "validate_pr_auc": run.results["methods"][name]["validate"]["pr_auc"]["mean"],
            }
        )
    return rows


def render_suite_markdown(results: dict[str, Any]) -> str:
    """Both windows, the chosen weights and the final test table."""
    text = render_markdown(
        results,
        methods=METHODS,
        title="Detector suite and ensemble",
        command="sentinelgraph detectors",
    ).rstrip("\n")
    sel = results["ensemble_selection"]
    weights = ", ".join(f"{n} {w:g}" for n, w in sel["weights"].items() if w)
    lines = [
        text,
        "",
        "## Ensemble weights chosen on validation",
        "",
        f"{sel['candidates']} weight vectors from the grid {sel['grid']} (at least "
        f"{sel['min_members']} members) were scored by mean validation PR-AUC over seeds. "
        f"Chosen: {weights} (validation PR-AUC {sel['validation_pr_auc']:.4f} ± "
        f"{sel['validation_pr_auc_std']:.4f}). The test window played no part.",
        "",
        "| Rank | Weights | Validate PR-AUC |",
        "| ---: | --- | ---: |",
    ]
    for i, cand in enumerate(sel["top"], start=1):
        w = ", ".join(f"{n} {v:g}" for n, v in cand["weights"].items() if v)
        lines.append(f"| {i} | {w} | {cand['validation_pr_auc']:.4f} |")
    lines += [
        "",
        "## Final results on the test window",
        "",
        "Every method, including those that did not help, in report order (not sorted by the "
        f"test result). Paired PR-AUC differences against `{REFERENCE}` (the Phase 4 model) "
        f"and against `{BAR}` (distinct source computers, the one-line heuristic to beat), "
        "with 95% cluster-bootstrap intervals.",
        "",
        f"| Method | Test PR-AUC [95% CI] | ROC-AUC | R@50 | Users caught @50 | minus {REFERENCE} "
        f"| minus {BAR} | Validate PR-AUC |",
        "| --- | ---: | ---: | ---: | ---: | --- | --- | ---: |",
    ]
    n_users = results["data"]["test"]["positive_users"]
    for row in results["final_test_table"]:
        pr = row["pr_auc"]
        ci = f" [{pr['ci'][0]:.4f}, {pr['ci'][1]:.4f}]" if "ci" in pr else ""
        diff = "-" if row["vs_reference"] is None else _delta(row["vs_reference"])
        bar = "-" if row["vs_bar"] is None else _delta(row["vs_bar"])
        lines.append(
            f"| {row['method']} | {pr['mean']:.4f}{ci} | {row['roc_auc']:.3f} "
            f"| {row['recall_at_50']:.3f} | {row['users_caught_at_50']:.1f} of {n_users} "
            f"| {diff} | {bar} | {row['validate_pr_auc']:.4f} |"
        )
    lines.append("")
    return "\n".join(lines)


def suite_summary(results: dict[str, Any]) -> dict[str, Any]:
    """Compact extract: data, selection, final table, run info."""
    run = {**results["run"], "features": _portable_path(results["run"]["features"])}
    table = [
        {k: (_round(v) if isinstance(v, float) else v) for k, v in row.items()}
        for row in results["final_test_table"]
    ]
    return {
        "data": results["data"],
        "ensemble_selection": results["ensemble_selection"],
        "final_test_table": table,
        "run": run,
    }


def write_suite_results(run: EvaluationRun, output_dir: Path) -> dict[str, Path]:
    """Write metrics.json, summary.json, comparison.md and pr_curves.png."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    paths = {
        "json": output_dir / "metrics.json",
        "summary": output_dir / "summary.json",
        "markdown": output_dir / "comparison.md",
    }
    paths["json"].write_text(
        json.dumps(_clean(run.results), indent=2) + "\n", encoding="utf-8", newline="\n"
    )
    paths["summary"].write_text(
        json.dumps(_clean(suite_summary(run.results)), indent=1) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    paths["markdown"].write_text(render_suite_markdown(run.results), encoding="utf-8", newline="\n")
    png = plot_pr_curves(run, output_dir / "pr_curves.png", PLOT_METHODS)
    if png is not None:
        paths["png"] = png
    return paths


def run_detector_suite(
    settings: Settings,
    parquet_dir: Path,
    features_dir: Path,
    graph_dir: Path,
    output_dir: Path,
    rebuild: bool = False,
) -> tuple[dict[str, Path], dict[str, Any]]:
    """Choose ensemble weights on validation, evaluate everything, write the reports."""
    started = time.perf_counter()
    memory = PeakMemory()
    features, graph_path = load_joined_features(
        settings, parquet_dir, features_dir, graph_dir, rebuild
    )
    labels = user_day_labels(load_redteam_parquet(parquet_dir))
    members = suite_members(
        settings.detectors, settings.model.contamination, settings.model.n_estimators
    )
    selection = select_weights(members, features, labels, settings)
    logger.info(
        "ensemble_weights_chosen",
        extra=fields(weights=selection["weights"], validate_pr_auc=selection["validation_pr_auc"]),
    )
    memory.sample()
    detectors = suite_detectors(members, selection["weights"])
    run = evaluate_detectors(features, labels, detectors, settings.evaluation)
    memory.sample()
    run.results["ensemble_selection"] = selection
    run.results["final_test_table"] = final_table(run, settings.evaluation.confidence)
    run.results["detectors_config"] = settings.detectors.model_dump(mode="json")
    run.results["run"] = {
        "features": str(graph_path),
        "runtime_seconds": round(time.perf_counter() - started, 1),
        "peak_rss_mb": memory.peak_mb,
        "sentinelgraph_version": __version__,
        "git_commit": git_commit(),
    }
    paths = write_suite_results(run, output_dir)
    logger.info("detector_suite_written", extra=fields(**{k: str(v) for k, v in paths.items()}))
    return paths, run.results


__all__ = [
    "BAR",
    "ENSEMBLES",
    "EVAL_SPLITS",
    "METHODS",
    "POOL",
    "SPEC_DETECTORS",
    "final_table",
    "run_detector_suite",
    "select_weights",
    "suite_detectors",
    "suite_members",
    "weight_grid",
]
