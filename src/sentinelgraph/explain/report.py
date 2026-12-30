"""Phase 7 report: explained alerts, the global view and attribution sanity checks.

Alerts are the top ``K`` user-days of each day by the explained detector
(``K`` = the largest evaluation budget, 50), on the validation and test
windows. The detector and every baseline are fitted on the fit window.
Labels are used only to mark which alerts are red-team user-days and in
the planted-attacker check; the explanations never see them.

Sanity checks:

* **Additivity.** The per-feature terms add up to the detector's score.
* **Deletion.** Setting an alert's top reasons to their fit-window medians
  should push it out of its day's top ``K`` far more often than setting the
  same number of random features. If not, the reasons do not explain it.
* **Planted attacker** (synthetic data only). The late attacker must be
  alerted, and its reasons must be behaviours the generator planted.
"""

import json
import time
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from sentinelgraph import __version__
from sentinelgraph.config.settings import Settings
from sentinelgraph.evaluation.ablation import _portable_path
from sentinelgraph.evaluation.comparison import (
    GRID,
    SERIES_COLORS,
    TEXT_PRIMARY,
    TEXT_SECONDARY,
    _clean,
)
from sentinelgraph.evaluation.harness import EVAL_SPLITS, _in_days
from sentinelgraph.evaluation.run import ensure_features
from sentinelgraph.explain.reasons import (
    FAMILY_OF,
    RELATIVE_FEATURES,
    AlertExplainer,
    Explanation,
)
from sentinelgraph.features.daily import FEATURE_COLUMNS, load_user_day_features
from sentinelgraph.labels.redteam import load_redteam_parquet, user_day_labels
from sentinelgraph.synthetic import LATE_REDTEAM_SIGNALS, LATE_REDTEAM_USER
from sentinelgraph.utils.logging_utils import fields, get_logger
from sentinelgraph.utils.run_info import PeakMemory, git_commit

logger = get_logger(__name__)


def daily_alerts(rows: pd.DataFrame, scores: np.ndarray, k: int) -> pd.DataFrame:
    """The top ``k`` user-days of each day, with their score and rank in the day.

    Ties are broken by user name, so the alert list is deterministic.
    """
    frame = rows[["day", "user"]].assign(score=scores).reset_index(drop=True)
    frame = frame.sort_values(["day", "score", "user"], ascending=[True, False, True])
    frame["rank"] = frame.groupby("day").cumcount() + 1
    out: pd.DataFrame = frame[frame["rank"] <= k].reset_index()  # "index" = row in ``rows``
    return out


def day_thresholds(day: np.ndarray, scores: np.ndarray, k: int) -> dict[int, float]:
    """Per day, the score an alert must stay above to keep its place in the top ``k``.

    That is the (k+1)-th highest score of the day: the best non-alert. Days with
    at most ``k`` user-days have no threshold (every user-day is an alert).
    """
    out = {}
    for d in np.unique(day):
        s = np.sort(scores[day == d])[::-1]
        out[int(d)] = float(s[k]) if len(s) > k else -np.inf
    return out


def deletion_check(
    explainer: AlertExplainer,
    rows: pd.DataFrame,
    alerts: pd.DataFrame,
    explanations: list[Explanation],
    k: int,
    draws: int,
    seed: int = 0,
) -> dict[str, Any]:
    """Share of alerts that leave their day's top ``k`` when their reasons are neutralised."""
    if alerts.empty:
        return {"alerts": 0}
    scores = alerts["score"].to_numpy()
    thresholds = day_thresholds(
        rows["day"].to_numpy(), explainer.score(rows), k
    )  # same scores as the alerts were ranked by
    limit = np.array([thresholds[int(d)] for d in alerts["day"]])
    base = rows.iloc[alerts["index"].to_numpy()].reset_index(drop=True)
    # Medians can be fractional (e.g. 46378.5), so count columns become floats.
    base = base.astype(dict.fromkeys(explainer.features, float))
    median = explainer.fit_median
    n_reasons = [len(e.reasons) for e in explanations]

    def neutralise(choose: list[list[str]]) -> np.ndarray:
        changed = base.copy()
        for i, cols in enumerate(choose):
            for col in cols:
                changed.at[i, col] = median[col]
        new: np.ndarray = explainer.score(changed)
        return new

    top = neutralise([[r.feature for r in e.reasons] for e in explanations])
    rng = np.random.default_rng(seed)
    features = explainer.features
    random_scores = [
        neutralise([list(rng.choice(features, size=n, replace=False)) for n in n_reasons])
        for _ in range(draws)
    ]
    dropped_random = np.mean([np.mean(r < limit) for r in random_scores])
    return {
        "alerts": len(alerts),
        "reasons_per_alert": float(np.mean(n_reasons)),
        "dropped_top_reasons": float(np.mean(top < limit)),
        "dropped_random_features": float(dropped_random),
        "median_score_drop_top_reasons": float(np.median(scores - top)),
        "median_score_drop_random_features": float(
            np.median(np.concatenate([scores - r for r in random_scores]))
        ),
        "random_draws": draws,
    }


def additivity_check(explainer: AlertExplainer, rows: pd.DataFrame) -> dict[str, float]:
    """Largest gap between the summed terms and the detector's score."""
    raw = explainer.model.contributions(rows).sum(axis=1)
    return {
        "max_abs_error": float(np.max(np.abs(raw - explainer.score(rows)))) if len(rows) else 0.0
    }


def planted_check(explanations: list[Explanation], alerts: pd.DataFrame, k: int) -> dict[str, Any]:
    """Synthetic data only: is the late attacker alerted, for planted reasons?"""
    user = f"{LATE_REDTEAM_USER}@DOM1"
    hits = [
        (e, r) for e, (_, r) in zip(explanations, alerts.iterrows(), strict=True) if e.user == user
    ]
    if not hits:
        return {"user": user, "alerted": False, "passed": False}
    e, row = hits[0]
    high = [r for r in e.reasons if r.direction == "high"]
    planted = [r.feature for r in high if r.feature in LATE_REDTEAM_SIGNALS]
    unplanted = [r.feature for r in high if r.feature not in LATE_REDTEAM_SIGNALS]
    low = [r.feature for r in e.reasons if r.direction == "low"]
    passed = not unplanted and len(planted) >= 3
    return {
        "user": user,
        "day": e.day,
        "alerted": True,
        "rank_in_day": int(row["rank"]),
        "budget": k,
        "planted_high_reasons": planted,
        "unplanted_high_reasons": unplanted,
        "low_reasons": low,
        "passed": passed,
    }


HABITUAL_RATIO = 1.5


def is_habitual(e: Explanation, min_history_days: int) -> bool | None:
    """True if every top reason with a personal baseline is at most 1.5x the user's median.

    Such an alert says "this account is always like this", not "something
    changed today". ``None`` when no reason has a personal baseline (no or too
    little history, or only features that are already relative).
    """
    ratios = [
        r.value / r.user_median
        for r in e.reasons
        if r.feature not in RELATIVE_FEATURES
        and r.user_days >= min_history_days
        and r.user_median
        and r.direction == "high"
    ]
    if not ratios:
        return None
    return max(ratios) <= HABITUAL_RATIO


def habitual_share(
    explanations: list[Explanation], redteam: np.ndarray, min_history_days: int
) -> dict[str, Any]:
    """How many alerts (and red-team alerts) are habitual outliers."""
    flags = [is_habitual(e, min_history_days) for e in explanations]
    known = [f for f in flags if f is not None]
    known_rt = [f for f, rt in zip(flags, redteam, strict=True) if rt and f is not None]
    return {
        "ratio": HABITUAL_RATIO,
        "alerts_with_baseline": len(known),
        "habitual": int(sum(known)),
        "redteam_alerts_with_baseline": len(known_rt),
        "redteam_habitual": int(sum(known_rt)),
    }


def global_view(explanations: list[Explanation], redteam: np.ndarray) -> list[dict[str, Any]]:
    """Per feature: how often it is a top reason, and its mean share of the alert's excess."""
    n = len(explanations)
    n_rt = int(redteam.sum())
    top: Counter[str] = Counter()
    top_rt: Counter[str] = Counter()
    low: Counter[str] = Counter()
    share: dict[str, float] = dict.fromkeys(FEATURE_COLUMNS, 0.0)
    for e, is_rt in zip(explanations, redteam, strict=True):
        for r in e.reasons:
            top[r.feature] += 1
            share[r.feature] = share.get(r.feature, 0.0) + r.share
            low[r.feature] += r.direction == "low"
            if is_rt:
                top_rt[r.feature] += 1
    rows = [
        {
            "feature": f,
            "family": FAMILY_OF.get(f, "other"),
            "top_reason_share": top[f] / n if n else 0.0,
            "mean_excess_share": share[f] / n if n else 0.0,
            "low_direction_share": low[f] / top[f] if top[f] else 0.0,
            "redteam_top_reason_share": top_rt[f] / n_rt if n_rt else None,
        }
        for f in FEATURE_COLUMNS
    ]
    rows.sort(key=lambda r: (-top[str(r["feature"])], str(r["feature"])))
    return rows


def plot_drivers(results: dict[str, Any], path: Path) -> Path | None:
    """One panel per split: share of alerts with each feature among the top reasons."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    splits = [s for s in EVAL_SPLITS if results["splits"].get(s, {}).get("alerts")]
    if not splits:
        return None
    fig, axes = plt.subplots(1, len(splits), figsize=(6.4 * len(splits), 6.2), squeeze=False)
    for ax, split in zip(axes[0], splits, strict=True):
        view = results["splits"][split]["global"][:12][::-1]
        names = [r["feature"] for r in view]
        values = [100 * r["top_reason_share"] for r in view]
        ax.barh(names, values, color=SERIES_COLORS[0], height=0.6)
        for y, v in enumerate(values):
            ax.text(v + 1, y, f"{v:.0f}%", va="center", fontsize=9, color=TEXT_PRIMARY)
        n = results["splits"][split]["alerts"]
        ax.set_title(f"{split.capitalize()}: {n:,} alerts", color=TEXT_PRIMARY, loc="left")
        ax.set_xlabel("Alerts with the feature among their top reasons (%)", color=TEXT_SECONDARY)
        ax.set_xlim(0, 110)
        ax.grid(axis="x", color=GRID, lw=0.8)
        ax.set_axisbelow(True)
        ax.tick_params(colors=TEXT_SECONDARY)
        for spine in ("top", "right"):
            ax.spines[spine].set_visible(False)
        for spine in ("left", "bottom"):
            ax.spines[spine].set_color(GRID)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def _alert_block(e: Explanation, rank: int, is_rt: bool) -> list[str]:
    tag = " · red-team user-day" if is_rt else ""
    lines = [f"**{e.user}, day {e.day}** (rank {rank} that day, score {e.score:.1f}{tag})", ""]
    lines += [f"{i}. {r.text}" for i, r in enumerate(e.reasons, start=1)]
    return [*lines, ""]


def render_alerts_markdown(results: dict[str, Any], details: dict[str, Any]) -> str:
    """The highest-scored alerts and every red-team alert, with their reasons."""
    cfg = results["config"]
    lines = [
        "# Explained alerts",
        "",
        "Generated by `sentinelgraph explain`. Alerts: the top "
        f"{results['budget']} user-days of each day by `{cfg['detector']}`, fitted on the fit "
        f"window. Reasons: the {cfg['top_reasons']} features with the largest exact "
        "contribution to the score, each compared with the user's own previous "
        f"{cfg['history_days']} days and with all fit-window user-days. Red-team marks come "
        "from the labels and are shown for evaluation only.",
        "",
    ]
    for split in EVAL_SPLITS:
        d = details.get(split)
        if not d:
            continue
        expl, alerts, rt = d["explanations"], d["alerts"], d["redteam"]
        order = np.argsort(-alerts["score"].to_numpy(), kind="stable")[: cfg["report_alerts"]]
        lines += [f"## {split.capitalize()}: highest-scored alerts", ""]
        for i in order:
            lines += _alert_block(expl[i], int(alerts.at[i, "rank"]), bool(rt[i]))
        rt_idx = [i for i in np.argsort(-alerts["score"].to_numpy(), kind="stable") if rt[i]]
        lines += [f"## {split.capitalize()}: alerts on red-team user-days ({len(rt_idx)})", ""]
        if not rt_idx:
            lines += ["None.", ""]
        for i in rt_idx:
            lines += _alert_block(expl[i], int(alerts.at[i, "rank"]), True)
    return "\n".join(lines)


def _habitual_line(h: dict[str, Any]) -> str:
    """One sentence on alerts that say "always like this" rather than "changed today"."""

    def part(n: int, total: int) -> str:
        return f"{n} of {total} ({_pct(n / total)})" if total else "none"

    return (
        f"Habitual outliers (every reason with a personal baseline at most {h['ratio']:g}× the "
        f"user's own median): {part(h['habitual'], h['alerts_with_baseline'])} of the alerts "
        "that have such a reason; "
        f"{part(h['redteam_habitual'], h['redteam_alerts_with_baseline'])} of the red-team ones."
    )


def _pct(x: float | None) -> str:
    return "-" if x is None else f"{100 * x:.0f}%"


def render_summary_markdown(results: dict[str, Any]) -> str:
    """Global view and sanity checks."""
    cfg = results["config"]
    lines = [
        "# Alert explanations: global view and sanity checks",
        "",
        f"Generated by `sentinelgraph explain`. Detector: `{cfg['detector']}`, fitted on days "
        f"{results['fit_days'][0]}-{results['fit_days'][1]}; alerts are the top "
        f"{results['budget']} user-days per day. Each alert gets its top "
        f"{cfg['top_reasons']} reasons (exact per-feature contributions).",
        "",
    ]
    if results["constant_features"]:
        names = ", ".join(f"`{f}`" for f in results["constant_features"])
        lines += [
            f"Features with one value on the whole fit window, left out of the detector: {names}.",
            "",
        ]
    lines += ["## Sanity checks", ""]
    lines += [
        "| Split | Alerts | Additivity: max error | Top reasons neutralised: alerts dropped | "
        "Random features neutralised: alerts dropped | Median score drop (top / random) |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for split in EVAL_SPLITS:
        s = results["splits"].get(split)
        if not s or not s["alerts"]:
            continue
        dl = s["deletion"]
        lines.append(
            f"| {split} | {s['alerts']:,} | {s['additivity']['max_abs_error']:.1e} "
            f"| {_pct(dl['dropped_top_reasons'])} | {_pct(dl['dropped_random_features'])} "
            f"| {dl['median_score_drop_top_reasons']:.1f} / "
            f"{dl['median_score_drop_random_features']:.1f} |"
        )
    lines += [
        "",
        "Neutralising a feature sets it to its fit-window median. An alert is dropped when its "
        "new score falls below the best non-alert of its day. Random features: as many as the "
        f"alert has reasons, {results['deletion_draws']} draws.",
        "",
    ]
    planted = results.get("planted")
    if planted:
        lines += ["### Planted attacker (synthetic data)", ""]
        if not planted["alerted"]:
            lines += [f"`{planted['user']}` was **not alerted**. Check failed.", ""]
        else:
            verdict = "passed" if planted["passed"] else "**failed**"
            lines += [
                f"`{planted['user']}` on day {planted['day']}: rank {planted['rank_in_day']} "
                f"(budget {planted['budget']}). Check {verdict}: every high-direction reason must "
                "be a behaviour the generator planted, and at least 3 must be.",
                "",
                f"- Planted, high: {', '.join(planted['planted_high_reasons']) or 'none'}",
                f"- Not planted, high: {', '.join(planted['unplanted_high_reasons']) or 'none'}",
                f"- Low-direction reasons: {', '.join(planted['low_reasons']) or 'none'}",
                "",
            ]
    lines += ["## Global view: which features drive alerts", ""]
    for split in EVAL_SPLITS:
        s = results["splits"].get(split)
        if not s or not s["alerts"]:
            continue
        lines += [
            f"### {split.capitalize()} ({s['alerts']:,} alerts, {s['redteam_alerts']} on "
            "red-team user-days)",
            "",
            _habitual_line(s["habitual"]),
            "",
            "| Feature | Family | Top reason in | Mean share of excess | Of which low | "
            "Top reason in red-team alerts |",
            "| --- | --- | ---: | ---: | ---: | ---: |",
        ]
        for r in s["global"]:
            if not r["top_reason_share"]:
                continue
            lines.append(
                f"| {r['feature']} | {r['family']} | {_pct(r['top_reason_share'])} "
                f"| {_pct(r['mean_excess_share'])} | {_pct(r['low_direction_share'])} "
                f"| {_pct(r['redteam_top_reason_share'])} |"
            )
        lines.append("")
    lines += [
        "Top reason in: share of alerts with the feature among their top reasons. Mean share "
        "of excess: its average part of the alert's positive contributions. Of which low: "
        "share of those reasons where the value was unusually low, not high.",
        "",
    ]
    return "\n".join(lines)


def run_explain(
    settings: Settings,
    parquet_dir: Path,
    features_dir: Path,
    output_dir: Path,
    rebuild: bool = False,
    synthetic: bool = False,
) -> tuple[dict[str, Path], dict[str, Any]]:
    """Explain every alert on validation and test; write the reports."""
    started = time.perf_counter()
    memory = PeakMemory()
    ev, cfg = settings.evaluation, settings.explain
    features_path = ensure_features(settings, parquet_dir, features_dir, rebuild)
    features = load_user_day_features(features_path)
    labels = user_day_labels(load_redteam_parquet(parquet_dir))
    positive = set(zip(labels["user"], labels["day"], strict=True))
    fit_rows = features[_in_days(features, ev.splits["fit"])].reset_index(drop=True)
    explainer = AlertExplainer(cfg).fit(fit_rows)
    budget = max(ev.budgets)
    results: dict[str, Any] = {
        "config": cfg.model_dump(mode="json"),
        "budget": budget,
        "fit_days": list(ev.splits["fit"]),
        "constant_features": explainer.model.constant_features,
        "deletion_draws": cfg.deletion_draws,
        "splits": {},
    }
    details: dict[str, Any] = {}
    all_alerts = []
    for split in EVAL_SPLITS:
        rows = features[_in_days(features, ev.splits[split])].reset_index(drop=True)
        alerts = daily_alerts(rows, explainer.score(rows), budget)
        expl = explainer.explain(rows.iloc[alerts["index"].to_numpy()], features)
        rt = np.array([(e.user, e.day) in positive for e in expl], dtype=bool)
        details[split] = {"explanations": expl, "alerts": alerts, "redteam": rt}
        results["splits"][split] = {
            "first_day": ev.splits[split][0],
            "last_day": ev.splits[split][1],
            "alerts": len(alerts),
            "redteam_alerts": int(rt.sum()),
            "additivity": additivity_check(explainer, rows),
            "deletion": deletion_check(explainer, rows, alerts, expl, budget, cfg.deletion_draws),
            "global": global_view(expl, rt),
            "habitual": habitual_share(expl, rt, cfg.min_history_days),
        }
        for e, (_, a), is_rt in zip(expl, alerts.iterrows(), rt, strict=True):
            all_alerts.append(
                {"split": split, "rank": int(a["rank"]), "redteam": bool(is_rt), **e.to_dict()}
            )
        memory.sample()
        if synthetic and split == "test":
            results["planted"] = planted_check(expl, alerts, budget)
    results["run"] = {
        "features": _portable_path(str(features_path)),
        "runtime_seconds": round(time.perf_counter() - started, 1),
        "peak_rss_mb": memory.peak_mb,
        "sentinelgraph_version": __version__,
        "git_commit": git_commit(),
    }
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    paths = {
        "summary_markdown": output_dir / "explanations.md",
        "alerts_markdown": output_dir / "alerts.md",
        "json": output_dir / "explanations.json",
        "alerts_json": output_dir / "alerts.json",
    }
    paths["summary_markdown"].write_text(
        render_summary_markdown(results), encoding="utf-8", newline="\n"
    )
    paths["alerts_markdown"].write_text(
        render_alerts_markdown(results, details), encoding="utf-8", newline="\n"
    )
    paths["json"].write_text(
        json.dumps(_clean(results), indent=1) + "\n", encoding="utf-8", newline="\n"
    )
    paths["alerts_json"].write_text(
        json.dumps(_clean(all_alerts)) + "\n", encoding="utf-8", newline="\n"
    )
    png = plot_drivers(results, output_dir / "feature_drivers.png")
    if png is not None:
        paths["png"] = png
    logger.info("explanations_written", extra=fields(**{k: str(v) for k, v in paths.items()}))
    return paths, results


def explain_one(
    settings: Settings, parquet_dir: Path, features_dir: Path, user: str, day: int
) -> Explanation:
    """Explain a single user-day (any day), with the detector fitted on the fit window."""
    features = load_user_day_features(ensure_features(settings, parquet_dir, features_dir))
    fit_rows = features[_in_days(features, settings.evaluation.splits["fit"])]
    row = features[(features["user"] == user) & (features["day"] == day)]
    if row.empty:
        raise ValueError(f"No activity for {user} on day {day}")
    explainer = AlertExplainer(settings.explain).fit(fit_rows.reset_index(drop=True))
    return explainer.explain(row, features)[0]
