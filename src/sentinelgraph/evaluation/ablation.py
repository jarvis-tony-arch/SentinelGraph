"""Feature-family ablation (Phase 4): what each family adds to PR-AUC.

The same Isolation Forest ranking as the Phase 3 baseline is fitted on a
growing feature set: volume, then + temporal, + novelty, + diversity, + peer.
The order is the spec's and is fixed in advance. Each step's PR-AUC change
over the previous step comes with a paired 95% interval: all detectors see the
same bootstrap resamples of users, so the interval is on the difference
itself (see :func:`sentinelgraph.evaluation.harness.paired_difference`).

Also reported, for context: each family on its own, the Phase 3 Isolation
Forest, random, and every single feature used directly as a ranking.

Selection happens on the validation window only, by a rule fixed before any
result was seen: the recommended feature set for later phases is the
cumulative step with the highest mean validation PR-AUC. Test results are
reported for every step, but play no part in that choice.
"""

import json
import time
from pathlib import Path
from typing import Any

from sentinelgraph import __version__
from sentinelgraph.config.settings import DEFAULT_MODEL_FEATURES, Settings
from sentinelgraph.evaluation.comparison import (
    GRID,
    SERIES_COLORS,
    TEXT_PRIMARY,
    TEXT_SECONDARY,
    _clean,
    _days,
)
from sentinelgraph.evaluation.harness import (
    EVAL_SPLITS,
    EvaluationRun,
    evaluate_detectors,
    paired_difference,
)
from sentinelgraph.evaluation.run import ensure_features
from sentinelgraph.features.daily import (
    FEATURE_COLUMNS,
    FEATURE_FAMILIES,
    load_user_day_features,
)
from sentinelgraph.labels.redteam import load_redteam_parquet, user_day_labels
from sentinelgraph.models.baselines import (
    ColumnRanking,
    Detector,
    IsolationForestRanking,
    RandomRanking,
)
from sentinelgraph.utils.logging_utils import fields, get_logger
from sentinelgraph.utils.run_info import PeakMemory, git_commit

logger = get_logger(__name__)

PHASE3_IF = "if_phase3_features"
FEATURE_PREFIX = "feature:"


def cumulative_steps() -> list[tuple[str, list[str]]]:
    """(name, columns) for each step of the ablation, in the fixed order."""
    steps: list[tuple[str, list[str]]] = []
    columns: list[str] = []
    for i, family in enumerate(FEATURE_FAMILIES):
        columns = columns + FEATURE_FAMILIES[family]
        steps.append((f"if_{i + 1}_{'+' if i else ''}{family}", list(columns)))
    return steps


def ablation_detectors(contamination: float = 0.02, n_estimators: int = 200) -> list[Detector]:
    """Every detector the ablation evaluates, in report order."""

    def forest(columns: list[str], name: str) -> IsolationForestRanking:
        return IsolationForestRanking(columns, contamination, n_estimators, name=name)

    detectors: list[Detector] = [RandomRanking(), forest(list(DEFAULT_MODEL_FEATURES), PHASE3_IF)]
    detectors += [forest(cols, name) for name, cols in cumulative_steps()]
    detectors += [forest(cols, f"if_only_{fam}") for fam, cols in FEATURE_FAMILIES.items()]
    detectors += [ColumnRanking(f"{FEATURE_PREFIX}{col}", col) for col in FEATURE_COLUMNS]
    return detectors


def summarise_ablation(run: EvaluationRun, confidence: float) -> dict[str, Any]:
    """Step-by-step PR-AUC changes, plus the validation-only selection."""
    steps = [name for name, _ in cumulative_steps()]
    out: dict[str, Any] = {"order": list(FEATURE_FAMILIES), "steps": {}, "comparisons": {}}
    for split in EVAL_SPLITS:
        rows = []
        for i, name in enumerate(steps):
            previous = steps[i - 1] if i else "random"
            rows.append(paired_difference(run, split, name, previous, confidence))
        out["steps"][split] = rows
        out["comparisons"][split] = [
            paired_difference(run, split, steps[-1], PHASE3_IF, confidence),
            paired_difference(
                run, split, steps[-1], "feature:unique_destination_computers", confidence
            ),
        ]
    methods = run.results["methods"]
    best = max(steps, key=lambda s: methods[s]["validate"]["pr_auc"]["mean"])
    out["selected_on_validation"] = {
        "rule": "cumulative step with the highest mean validation PR-AUC "
        "(a tie goes to the smaller feature set)",
        "step": best,
        "columns": dict(cumulative_steps())[best],
    }
    return out


def _pr(results: dict[str, Any], name: str, split: str) -> str:
    entry = results["methods"][name][split]["pr_auc"]
    text = f"{entry['mean']:.4f}"
    if results["methods"][name]["stochastic"]:
        text += f" ± {entry['std']:.4f}"
    if "ci" in entry:
        text += f" [{entry['ci'][0]:.4f}, {entry['ci'][1]:.4f}]"
    return text


def _delta(d: dict[str, Any]) -> str:
    text = f"{d['delta_pr_auc']:+.4f}"
    if "ci" in d:
        text += f" [{d['ci'][0]:+.4f}, {d['ci'][1]:+.4f}]"
    return text


def render_ablation_markdown(results: dict[str, Any]) -> str:
    """Tables for the ablation report."""
    ab, data, k = results["ablation"], results["data"], max(results["config"]["budgets"])
    splits = results["splits"]
    lines = [
        "# Feature-family ablation",
        "",
        "Isolation Forest on a growing feature set, fitted on "
        f"{_days(splits['fit']['first_day'], splits['fit']['last_day'])}. "
        "PR-AUC: mean ± std over seeds [95% CI, cluster bootstrap over users]. "
        "Δ: change over the previous step, with a paired 95% interval.",
        "",
    ]
    for split in EVAL_SPLITS:
        d = data[split]
        lines += [
            f"## {split.capitalize()}: {_days(d['first_day'], d['last_day'])}",
            "",
            f"{d['user_days']:,} user-days, {d['positive_user_days']} positive, "
            f"{d['positive_users']} red-team users ({d['positive_users_new']} new).",
            "",
            f"| Step | Features | PR-AUC | Δ PR-AUC | Users caught @{k}/day |",
            "| --- | ---: | --- | --- | ---: |",
        ]
        for (name, cols), delta in zip(cumulative_steps(), ab["steps"][split], strict=True):
            caught = results["methods"][name][split][f"users_caught_at_{k}"]["mean"]
            lines.append(
                f"| {name} | {len(cols)} | {_pr(results, name, split)} | {_delta(delta)} "
                f"| {caught:.1f} of {d['positive_users']} |"
            )
        lines += ["", "| Reference | PR-AUC |", "| --- | --- |"]
        for name in ["random", PHASE3_IF, *[f"if_only_{f}" for f in FEATURE_FAMILIES]]:
            lines.append(f"| {name} | {_pr(results, name, split)} |")
        lines += ["", "All features against references (paired):", ""]
        for comp in ab["comparisons"][split]:
            lines.append(f"- {comp['better']} minus {comp['baseline']}: {_delta(comp)}")
        lines.append("")
    singles = [m for m in results["methods"] if m.startswith(FEATURE_PREFIX)]
    lines += [
        "## Single features used directly as rankings",
        "",
        "Sorted by validation PR-AUC.",
        "",
        "| Feature | Validate PR-AUC | Test PR-AUC |",
        "| --- | --- | --- |",
    ]
    singles.sort(key=lambda m: -results["methods"][m]["validate"]["pr_auc"]["mean"])
    for name in singles:
        lines.append(
            f"| {name.removeprefix(FEATURE_PREFIX)} | {_pr(results, name, 'validate')} "
            f"| {_pr(results, name, 'test')} |"
        )
    sel = ab["selected_on_validation"]
    lines += [
        "",
        "## Selected on validation",
        "",
        f"Rule, fixed in advance: {sel['rule']}. Selected: **{sel['step']}** "
        f"({len(sel['columns'])} features).",
        "",
    ]
    return "\n".join(lines)


def plot_ablation(results: dict[str, Any], path: Path) -> Path:
    """PR-AUC per cumulative step with 95% intervals, one panel per split."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    steps = [name for name, _ in cumulative_steps()]
    fig, axes = plt.subplots(1, len(EVAL_SPLITS), figsize=(11, 4.2), facecolor="white")
    for ax, split in zip(axes, EVAL_SPLITS, strict=True):
        means, lows, highs = [], [], []
        for name in steps:
            entry = results["methods"][name][split]["pr_auc"]
            ci = entry.get("ci", [entry["mean"], entry["mean"]])
            means.append(entry["mean"])
            lows.append(entry["mean"] - ci[0])
            highs.append(ci[1] - entry["mean"])
        x = range(len(steps))
        ax.errorbar(
            x,
            means,
            yerr=[lows, highs],
            fmt="o",
            color=SERIES_COLORS[0],
            ecolor=SERIES_COLORS[0],
            elinewidth=2,
            capsize=4,
            markersize=8,
            label="Isolation Forest, cumulative families",
        )
        for ref, color, label in [
            (PHASE3_IF, SERIES_COLORS[1], "Phase 3 Isolation Forest"),
            ("feature:unique_destination_computers", SERIES_COLORS[2], "distinct destinations"),
            ("random", TEXT_SECONDARY, "random"),
        ]:
            value = results["methods"][ref][split]["pr_auc"]["mean"]
            ax.axhline(value, color=color, linewidth=2, linestyle="--", label=label)
        d = results["data"][split]
        ax.set_title(
            f"{split.capitalize()} ({_days(d['first_day'], d['last_day'])})",
            color=TEXT_PRIMARY,
            fontsize=11,
        )
        ax.set_xticks(list(x))
        ax.set_xticklabels([s.split("_", 2)[2] for s in steps], color=TEXT_SECONDARY)
        ax.set_ylabel("PR-AUC", color=TEXT_SECONDARY)
        ax.set_yscale("log")
        ax.grid(axis="y", color=GRID, linewidth=1)
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            ax.spines[side].set_color(GRID)
        ax.tick_params(colors=TEXT_SECONDARY)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="lower center",
        ncol=len(labels),
        frameon=False,
        fontsize=9,
        labelcolor=TEXT_PRIMARY,
    )
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    path = Path(path)
    fig.savefig(path, dpi=150, facecolor="white")
    plt.close(fig)
    return path


def _round(value: Any) -> Any:
    if isinstance(value, float):
        return round(value, 6)
    if isinstance(value, list):
        return [_round(v) for v in value]
    return value


def _portable_path(path: str) -> str:
    """The path relative to the working directory, so no user folder is stored."""
    try:
        return Path(path).resolve().relative_to(Path.cwd().resolve()).as_posix()
    except ValueError:
        return Path(path).name


def ablation_summary(results: dict[str, Any]) -> dict[str, Any]:
    """A compact, shareable extract: the ablation, data summary, run info and
    every method's PR-AUC (without per-seed values)."""
    run = {**results["run"], "features": _portable_path(results["run"]["features"])}
    pr_auc = {
        name: {
            split: {
                key: _round(value)
                for key, value in method[split]["pr_auc"].items()
                if key != "per_seed"
            }
            for split in EVAL_SPLITS
        }
        for name, method in results["methods"].items()
    }
    return {"data": results["data"], "ablation": results["ablation"], "run": run, "pr_auc": pr_auc}


def write_ablation(run: EvaluationRun, output_dir: Path) -> dict[str, Path]:
    """Write metrics.json, summary.json, ablation.md and ablation.png."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    paths = {
        "json": output_dir / "metrics.json",
        "summary": output_dir / "summary.json",
        "markdown": output_dir / "ablation.md",
        "png": output_dir / "ablation.png",
    }
    paths["json"].write_text(
        json.dumps(_clean(run.results), indent=2) + "\n", encoding="utf-8", newline="\n"
    )
    summary = _clean(ablation_summary(run.results))
    paths["summary"].write_text(
        json.dumps(summary, separators=(",", ":")) + "\n", encoding="utf-8", newline="\n"
    )
    paths["markdown"].write_text(
        render_ablation_markdown(run.results), encoding="utf-8", newline="\n"
    )
    plot_ablation(run.results, paths["png"])
    return paths


def run_ablation(
    settings: Settings,
    parquet_dir: Path,
    features_dir: Path,
    output_dir: Path,
    rebuild_features: bool = False,
) -> tuple[dict[str, Path], dict[str, Any]]:
    """Build features if needed, run the ablation and write its reports."""
    started = time.perf_counter()
    memory = PeakMemory()
    path = ensure_features(settings, parquet_dir, features_dir, rebuild_features)
    features = load_user_day_features(path)
    labels = user_day_labels(load_redteam_parquet(parquet_dir))
    memory.sample()
    detectors = ablation_detectors(settings.model.contamination, settings.model.n_estimators)
    run = evaluate_detectors(features, labels, detectors, settings.evaluation)
    memory.sample()
    run.results["ablation"] = summarise_ablation(run, settings.evaluation.confidence)
    run.results["run"] = {
        "features": str(path),
        "runtime_seconds": round(time.perf_counter() - started, 1),
        "peak_rss_mb": memory.peak_mb,
        "sentinelgraph_version": __version__,
        "git_commit": git_commit(),
    }
    paths = write_ablation(run, output_dir)
    logger.info("ablation_written", extra=fields(**{k: str(v) for k, v in paths.items()}))
    return paths, run.results
