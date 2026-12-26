"""Graph-based against tabular detection, and their ensembles (Phase 5).

Every detector below is fixed in advance and runs through the Phase 3 harness
on the same splits, seeds, budgets and bootstrap resamples:

* ``tabular_if``: Isolation Forest on the 26 Phase 4 features (the set selected
  on validation in Phase 4).
* ``tabular_best_feature``: distinct source computers, the best single feature
  on Phase 4 validation.
* ``graph_link_anomaly``: the link-anomaly score of the day's most surprising
  new edge (``link_surprise_max``). No fitting.
* ``graph_if``: Isolation Forest on the 8 graph features.
* ``ensemble_link_tabular_if`` and ``ensemble_link_best_feature``: rank averages
  of the link-anomaly score with each tabular detector.
* ``if_tabular_plus_graph``: Isolation Forest on all 34 features.
* ``graph_learned_link``: the learned link model (node2vec + logistic scorer,
  fitted on the fit window) on the day's most surprising machine-to-machine
  edge, new or not (``learned_link_max``).
* ``ensemble_learned_link`` and ``ensemble_learned_best_feature``: rank
  averages of the learned score with the explainable link score and with the
  best tabular feature.

For context, every graph feature is also used directly as a ranking.

Paired PR-AUC differences (shared user resamples) answer the questions the
spec asks: does graph detection beat tabular detection, and does combining
them beat either one?
"""

import json
import time
from pathlib import Path
from typing import Any

import pandas as pd

from sentinelgraph import __version__
from sentinelgraph.config.settings import Settings
from sentinelgraph.evaluation.ablation import _portable_path, _round
from sentinelgraph.evaluation.comparison import _clean, plot_pr_curves, render_markdown
from sentinelgraph.evaluation.harness import (
    EVAL_SPLITS,
    EvaluationRun,
    evaluate_detectors,
    paired_difference,
)
from sentinelgraph.evaluation.run import ensure_features
from sentinelgraph.features.daily import FEATURE_COLUMNS, load_user_day_features
from sentinelgraph.graph.build import ensure_graph
from sentinelgraph.graph.builder import GRAPH_FEATURES
from sentinelgraph.graph.learned import LEARNED_FEATURES, ensure_learned
from sentinelgraph.labels.redteam import load_redteam_parquet, user_day_labels
from sentinelgraph.models.baselines import (
    ColumnRanking,
    Detector,
    IsolationForestRanking,
    RandomRanking,
)
from sentinelgraph.models.ensemble import RankAverage
from sentinelgraph.utils.logging_utils import fields, get_logger
from sentinelgraph.utils.run_info import PeakMemory, git_commit

logger = get_logger(__name__)

BEST_TABULAR_FEATURE = "unique_source_computers"  # best on Phase 4 validation
LINK_SCORE = "link_surprise_max"
LEARNED_SCORE = "learned_link_max"
MAIN_METHODS = [
    "random",
    "tabular_if",
    "tabular_best_feature",
    "graph_link_anomaly",
    "graph_if",
    "ensemble_link_tabular_if",
    "ensemble_link_best_feature",
    "if_tabular_plus_graph",
    "graph_learned_link",
    "ensemble_learned_link",
    "ensemble_learned_best_feature",
]
PLOT_METHODS = [
    "tabular_if",
    "tabular_best_feature",
    "graph_link_anomaly",
    "graph_if",
    "ensemble_link_best_feature",
    "graph_learned_link",
]
COMPARISONS = [
    ("graph_link_anomaly", "tabular_if"),
    ("graph_link_anomaly", "tabular_best_feature"),
    ("graph_if", "tabular_if"),
    ("ensemble_link_tabular_if", "tabular_if"),
    ("ensemble_link_tabular_if", "graph_link_anomaly"),
    ("ensemble_link_best_feature", "tabular_best_feature"),
    ("ensemble_link_best_feature", "graph_link_anomaly"),
    ("if_tabular_plus_graph", "tabular_if"),
    ("graph_learned_link", "graph_link_anomaly"),
    ("graph_learned_link", "tabular_if"),
    ("graph_learned_link", "tabular_best_feature"),
    ("ensemble_learned_link", "graph_link_anomaly"),
    ("ensemble_learned_best_feature", "tabular_best_feature"),
]
GRAPH_PREFIX = "graph_feature:"


def graph_detectors(contamination: float = 0.02, n_estimators: int = 200) -> list[Detector]:
    """Every detector of the comparison, in report order."""

    def forest(columns: list[str], name: str) -> IsolationForestRanking:
        return IsolationForestRanking(columns, contamination, n_estimators, name=name)

    def link() -> ColumnRanking:
        return ColumnRanking("graph_link_anomaly", LINK_SCORE)

    def tab_if() -> IsolationForestRanking:
        return forest(list(FEATURE_COLUMNS), "tabular_if")

    def best() -> ColumnRanking:
        return ColumnRanking("tabular_best_feature", BEST_TABULAR_FEATURE)

    def learned() -> ColumnRanking:
        return ColumnRanking("graph_learned_link", LEARNED_SCORE)

    detectors: list[Detector] = [
        RandomRanking(),
        tab_if(),
        best(),
        link(),
        forest(list(GRAPH_FEATURES), "graph_if"),
        RankAverage("ensemble_link_tabular_if", [link(), tab_if()]),
        RankAverage("ensemble_link_best_feature", [link(), best()]),
        forest([*FEATURE_COLUMNS, *GRAPH_FEATURES], "if_tabular_plus_graph"),
        learned(),
        RankAverage("ensemble_learned_link", [link(), learned()]),
        RankAverage("ensemble_learned_best_feature", [learned(), best()]),
    ]
    detectors += [
        ColumnRanking(f"{GRAPH_PREFIX}{c}", c) for c in [*GRAPH_FEATURES, *LEARNED_FEATURES]
    ]
    return detectors


def summarise_comparisons(run: EvaluationRun, confidence: float) -> dict[str, Any]:
    """Paired differences and the best main method on validation."""
    methods = run.results["methods"]
    out: dict[str, Any] = {
        split: [paired_difference(run, split, a, b, confidence) for a, b in COMPARISONS]
        for split in EVAL_SPLITS
    }
    candidates = [m for m in MAIN_METHODS if m != "random"]
    best = max(candidates, key=lambda m: methods[m]["validate"]["pr_auc"]["mean"])
    out["best_on_validation"] = best
    return out


def _delta(d: dict[str, Any]) -> str:
    text = f"{d['delta_pr_auc']:+.4f}"
    if "ci" in d:
        text += f" [{d['ci'][0]:+.4f}, {d['ci'][1]:+.4f}]"
    return text


def render_graph_markdown(results: dict[str, Any]) -> str:
    """Main comparison table, paired differences and single graph features."""
    text = render_markdown(
        results,
        methods=MAIN_METHODS,
        title="Graph against tabular detection",
        command="sentinelgraph graph-evaluate",
    )
    comp = results["comparisons"]
    lines = [text.rstrip("\n"), "", "## Paired PR-AUC differences", ""]
    lines += ["| A minus B | Validate | Test |", "| --- | --- | --- |"]
    for i, (a, b) in enumerate(COMPARISONS):
        lines.append(
            f"| {a} minus {b} | {_delta(comp['validate'][i])} | {_delta(comp['test'][i])} |"
        )
    lines += [
        "",
        f"Best main method on validation: **{comp['best_on_validation']}**.",
        "",
        "## Graph features used directly as rankings",
        "",
        "| Feature | Validate PR-AUC | Test PR-AUC |",
        "| --- | --- | --- |",
    ]
    for name in [*GRAPH_FEATURES, *LEARNED_FEATURES]:
        m = results["methods"][f"{GRAPH_PREFIX}{name}"]
        val, test = m["validate"]["pr_auc"]["mean"], m["test"]["pr_auc"]["mean"]
        lines.append(f"| {name} | {val:.4f} | {test:.4f} |")
    lines.append("")
    return "\n".join(lines)


def graph_summary(results: dict[str, Any]) -> dict[str, Any]:
    """Compact, shareable extract (no per-seed values)."""
    run = {**results["run"], "features": _portable_path(results["run"]["features"])}
    metrics = {
        name: {
            split: {
                key: {k: _round(v) for k, v in entry.items() if k != "per_seed"}
                for key, entry in method[split].items()
            }
            for split in EVAL_SPLITS
        }
        for name, method in results["methods"].items()
        if name in MAIN_METHODS
    }
    return {
        "data": results["data"],
        "comparisons": results["comparisons"],
        "run": run,
        "main_methods": metrics,
    }


def write_graph_results(run: EvaluationRun, output_dir: Path) -> dict[str, Path]:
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
        json.dumps(_clean(graph_summary(run.results)), separators=(",", ":")) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    paths["markdown"].write_text(render_graph_markdown(run.results), encoding="utf-8", newline="\n")
    png = plot_pr_curves(run, output_dir / "pr_curves.png", PLOT_METHODS)
    if png is not None:
        paths["png"] = png
    return paths


def load_joined_features(
    settings: Settings,
    parquet_dir: Path,
    features_dir: Path,
    graph_dir: Path,
    rebuild: bool = False,
) -> tuple[pd.DataFrame, Path]:
    """Phase 4, graph and learned-link features for the same user-days, built if needed."""
    splits = settings.evaluation.splits
    first, last = splits["fit"][0], splits["test"][1]
    tab_path = ensure_features(settings, parquet_dir, features_dir, rebuild)
    graph_path = ensure_graph(
        parquet_dir, graph_dir, first, last, settings.evaluation.population, settings.graph, rebuild
    )
    learned_path = ensure_learned(graph_dir, splits["fit"], settings.link_model, rebuild)
    tab = load_user_day_features(tab_path)
    graph = pd.read_parquet(graph_path).merge(
        pd.read_parquet(learned_path), on=["day", "user"], how="left", validate="one_to_one"
    )
    joined = tab.merge(graph, on=["day", "user"], how="left", validate="one_to_one")
    missing = joined[[*GRAPH_FEATURES, *LEARNED_FEATURES]].isna().any(axis=1).sum()
    if missing:
        raise ValueError(f"{missing} user-days have no graph features; rebuild with --rebuild")
    return joined, graph_path


def run_graph_evaluation(
    settings: Settings,
    parquet_dir: Path,
    features_dir: Path,
    graph_dir: Path,
    output_dir: Path,
    rebuild: bool = False,
) -> tuple[dict[str, Path], dict[str, Any]]:
    """Build what is missing, evaluate every detector, write the reports."""
    started = time.perf_counter()
    memory = PeakMemory()
    features, graph_path = load_joined_features(
        settings, parquet_dir, features_dir, graph_dir, rebuild
    )
    labels = user_day_labels(load_redteam_parquet(parquet_dir))
    memory.sample()
    detectors = graph_detectors(settings.model.contamination, settings.model.n_estimators)
    run = evaluate_detectors(features, labels, detectors, settings.evaluation)
    memory.sample()
    run.results["comparisons"] = summarise_comparisons(run, settings.evaluation.confidence)
    run.results["run"] = {
        "features": str(graph_path),
        "runtime_seconds": round(time.perf_counter() - started, 1),
        "peak_rss_mb": memory.peak_mb,
        "sentinelgraph_version": __version__,
        "git_commit": git_commit(),
    }
    paths = write_graph_results(run, output_dir)
    logger.info("graph_evaluation_written", extra=fields(**{k: str(v) for k, v in paths.items()}))
    return paths, run.results
