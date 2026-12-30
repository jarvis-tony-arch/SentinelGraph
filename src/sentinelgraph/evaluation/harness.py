"""Time-split evaluation harness (Phase 3).

Unit of detection: the user-day. Each detector is fitted on the fit window and
scores every user-day in the validation and test windows. Labels are joined
only here, after scoring.

Metrics, for each detector and each evaluated split:

* ``pr_auc`` (average precision, primary) and ``roc_auc`` over user-days.
* At each alert budget K (alerts per day; the top K user-days of each day are
  alerted, ties broken at random per seed):
  ``precision_at_K``, ``recall_at_K`` (share of positive user-days alerted),
  ``users_caught_at_K`` (red-team users with at least one alerted positive
  user-day), ``users_caught_new_at_K`` (the same, counting only users with no
  red-team activity in earlier splits), ``median_ttd_hours_at_K``.
* Time-to-detect: from a user's first red-team event in the split to the end
  of the first day on which one of their positive user-days is alerted. Alerts
  are raised once a day's logs are complete, so the end of the day is the
  earliest an analyst could see them.
* User-level rollup: each user's maximum score over the split, then
  ``user_pr_auc`` and ``user_roc_auc`` over users.

Uncertainty:

* Stochastic detectors run once per seed; results are mean and standard
  deviation over seeds. Deterministic detectors also run per seed, because
  the seed breaks ties in top-K.
* 95% confidence intervals come from a cluster bootstrap over users on the
  first seed's run: users are resampled with replacement and keep all their
  user-days, since one user's days are not independent. Every detector sees
  the same resamples, so intervals are comparable, and the difference between
  two detectors has a paired interval (:func:`paired_difference`).

Nothing here tunes a threshold: budgets are fixed in advance.
"""

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import precision_recall_curve

from sentinelgraph.config.settings import EvaluationConfig
from sentinelgraph.evaluation.ranking import SortedRanking, average_precision, roc_auc
from sentinelgraph.ingest.chunked import SECONDS_PER_DAY
from sentinelgraph.models.baselines import Detector
from sentinelgraph.utils.logging_utils import fields, get_logger

logger = get_logger(__name__)

EVAL_SPLITS = ("validate", "test")


@dataclass
class _SplitData:
    """One evaluated split: rows, labels and helpers shared by all detectors."""

    name: str
    rows: pd.DataFrame
    y: np.ndarray
    day: np.ndarray
    user_codes: np.ndarray
    n_users: int
    first_ts: np.ndarray
    new_users: set[str]
    summary: dict[str, Any]


def _in_days(frame: pd.DataFrame, days: tuple[int, int]) -> pd.Series:
    return frame["day"].between(days[0], days[1])


def _split_data(
    name: str, features: pd.DataFrame, labels: pd.DataFrame, cfg: EvaluationConfig
) -> _SplitData:
    days = cfg.splits[name]
    rows = features[_in_days(features, days)].reset_index(drop=True)
    split_labels = labels[_in_days(labels, days)]
    rows = rows.merge(split_labels, on=["user", "day"], how="left", validate="one_to_one")
    y = rows["redteam_events"].notna().to_numpy()
    codes, uniques = pd.factorize(rows["user"])
    earlier = set(labels.loc[labels["day"] < days[0], "user"])
    positive_users = set(rows.loc[y, "user"])
    summary = {
        "first_day": days[0],
        "last_day": days[1],
        "first_second": days[0] * SECONDS_PER_DAY,
        "end_second_exclusive": (days[1] + 1) * SECONDS_PER_DAY,
        "user_days": len(rows),
        "users": len(uniques),
        "positive_user_days": int(y.sum()),
        "positive_users": len(positive_users),
        "positive_users_new": len(positive_users - earlier),
        # Red-team user-days with no scored activity (e.g. filtered population).
        "positive_user_days_unobserved": len(split_labels) - int(y.sum()),
        "prevalence": float(y.mean()) if len(y) else float("nan"),
    }
    return _SplitData(
        name=name,
        rows=rows,
        y=y,
        day=rows["day"].to_numpy(),
        user_codes=codes,
        n_users=len(uniques),
        first_ts=rows["first_redteam_ts"].to_numpy(dtype=float),
        new_users=positive_users - earlier,
        summary=summary,
    )


def _alerts(scores: np.ndarray, day: np.ndarray, k: int, tie: np.ndarray) -> np.ndarray:
    """Boolean mask of the top ``k`` scores within each day."""
    order = np.lexsort((tie, -scores, day))
    sorted_day = day[order]
    starts = np.r_[0, np.flatnonzero(np.diff(sorted_day)) + 1]
    group_start = np.repeat(starts, np.diff(np.r_[starts, len(order)]))
    alerted = np.zeros(len(scores), dtype=bool)
    alerted[order] = (np.arange(len(order)) - group_start) < k
    return alerted


def _user_rollup(data: _SplitData, scores: np.ndarray) -> tuple[float, float]:
    frame = pd.DataFrame({"user": data.user_codes, "score": scores, "y": data.y})
    per_user = frame.groupby("user").agg(score=("score", "max"), y=("y", "max"))
    ranking = SortedRanking.from_scores(per_user["score"].to_numpy(), per_user["y"].to_numpy())
    return average_precision(ranking), roc_auc(ranking)


def _budget_metrics(data: _SplitData, alerted: np.ndarray, k: int) -> dict[str, float | int | None]:
    hits = alerted & data.y
    n_alerts = int(alerted.sum())
    n_pos = int(data.y.sum())
    caught = data.rows.loc[hits, ["user", "day"]]
    users = set(caught["user"])
    ttd: float | None = None
    if users:
        first_alert_day = caught.groupby("user")["day"].min()
        pos = data.rows.loc[data.y, ["user", "first_redteam_ts"]]
        first_event = pos.groupby("user")["first_redteam_ts"].min()
        delay = (first_alert_day + 1) * SECONDS_PER_DAY - first_event.loc[first_alert_day.index]
        ttd = float(np.median(delay.to_numpy(dtype=float)) / 3600)
    return {
        f"precision_at_{k}": int(hits.sum()) / n_alerts if n_alerts else None,
        f"recall_at_{k}": int(hits.sum()) / n_pos if n_pos else None,
        f"users_caught_at_{k}": len(users),
        f"users_caught_new_at_{k}": len(users & data.new_users),
        f"median_ttd_hours_at_{k}": ttd,
    }


def _point_metrics(
    data: _SplitData, scores: np.ndarray, budgets: Sequence[int], seed: int
) -> tuple[dict[str, Any], SortedRanking, dict[int, np.ndarray]]:
    ranking = SortedRanking.from_scores(scores, data.y)
    user_ap, user_roc = _user_rollup(data, scores)
    metrics: dict[str, Any] = {
        "pr_auc": average_precision(ranking),
        "roc_auc": roc_auc(ranking),
        "user_pr_auc": user_ap,
        "user_roc_auc": user_roc,
    }
    tie = np.random.default_rng(seed).random(len(scores))
    masks = {}
    for k in budgets:
        masks[k] = _alerts(scores, data.day, k, tie)
        metrics.update(_budget_metrics(data, masks[k], k))
    return metrics, ranking, masks


def _bootstrap(
    data: _SplitData,
    ranking: SortedRanking,
    masks: dict[int, np.ndarray],
    cfg: EvaluationConfig,
) -> tuple[dict[str, tuple[float, float]], np.ndarray]:
    """Percentile intervals from a cluster bootstrap over users, and the PR-AUC draws."""
    if cfg.bootstrap_samples == 0 or data.n_users == 0:
        return {}, np.empty(0)
    rng = np.random.default_rng(cfg.bootstrap_seed)
    probs = np.full(data.n_users, 1 / data.n_users)
    draws: dict[str, list[float]] = {"pr_auc": [], "roc_auc": []}
    yf = data.y.astype(float)
    for k in masks:
        draws[f"precision_at_{k}"] = []
        draws[f"recall_at_{k}"] = []
    for _ in range(cfg.bootstrap_samples):
        w = rng.multinomial(data.n_users, probs)[data.user_codes].astype(float)
        draws["pr_auc"].append(average_precision(ranking, w))
        draws["roc_auc"].append(roc_auc(ranking, w))
        wy = w * yf
        total_pos = wy.sum()
        for k, mask in masks.items():
            alerted_w = w[mask].sum()
            hit_w = wy[mask].sum()
            draws[f"precision_at_{k}"].append(hit_w / alerted_w if alerted_w else np.nan)
            draws[f"recall_at_{k}"].append(hit_w / total_pos if total_pos else np.nan)
    alpha = (1 - cfg.confidence) / 2 * 100
    out = {}
    for name, values in draws.items():
        arr = np.asarray(values, dtype=float)
        if np.isnan(arr).all():
            continue
        low, high = np.nanpercentile(arr, [alpha, 100 - alpha])
        out[name] = (float(low), float(high))
    return out, np.asarray(draws["pr_auc"], dtype=float)


def _summarise(
    per_seed: list[dict[str, Any]], ci: dict[str, tuple[float, float]]
) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for key in per_seed[0]:
        values = [m[key] for m in per_seed]
        numbers = [float(v) for v in values if v is not None and not np.isnan(v)]
        entry: dict[str, Any] = {
            "mean": float(np.mean(numbers)) if numbers else None,
            "std": float(np.std(numbers, ddof=1)) if len(numbers) > 1 else 0.0,
            "per_seed": [None if v is None or np.isnan(v) else float(v) for v in values],
        }
        if key in ci:
            entry["ci"] = list(ci[key])
        out[key] = entry
    return out


@dataclass
class EvaluationRun:
    """Results, plus first-seed PR curves and PR-AUC bootstrap draws (not in JSON).

    ``pr_auc_draws[split][detector]`` holds one PR-AUC per bootstrap resample.
    Resample ``i`` is the same set of users for every detector.
    """

    results: dict[str, Any]
    curves: dict[str, dict[str, tuple[np.ndarray, np.ndarray]]]
    pr_auc_draws: dict[str, dict[str, np.ndarray]]


def paired_difference(
    run: EvaluationRun, split: str, better: str, baseline: str, confidence: float
) -> dict[str, Any]:
    """PR-AUC of ``better`` minus ``baseline`` on ``split``, with a paired interval.

    The point estimate is the difference of the seed means. The interval comes
    from the first seed's bootstrap draws, paired by resample, so it reflects
    which users happen to be sampled but not seed-to-seed variation (reported
    separately as each method's std).
    """
    methods = run.results["methods"]
    delta = methods[better][split]["pr_auc"]["mean"] - methods[baseline][split]["pr_auc"]["mean"]
    out: dict[str, Any] = {"better": better, "baseline": baseline, "delta_pr_auc": delta}
    a, b = run.pr_auc_draws[split].get(better), run.pr_auc_draws[split].get(baseline)
    if a is not None and b is not None and len(a) and len(a) == len(b):
        diff = a - b
        alpha = (1 - confidence) / 2 * 100
        low, high = np.nanpercentile(diff, [alpha, 100 - alpha])
        out["ci"] = [float(low), float(high)]
        # Resamples with no positive user-day have no PR-AUC; leave them out.
        valid = diff[~np.isnan(diff)]
        out["share_of_resamples_better"] = float(np.mean(valid > 0)) if len(valid) else None
    return out


def evaluate_detectors(
    features: pd.DataFrame,
    labels: pd.DataFrame,
    detectors: Sequence[Detector],
    cfg: EvaluationConfig,
) -> EvaluationRun:
    """Fit each detector on the fit window and evaluate it on validate and test.

    Args:
        features: user-day features (``day``, ``user``, feature columns).
        labels: :func:`sentinelgraph.labels.redteam.user_day_labels` output.
        detectors: objects with ``fit(train, seed)`` and ``score(rows)``.
        cfg: splits, budgets, seeds and bootstrap settings.
    """
    fit_rows = features[_in_days(features, cfg.splits["fit"])].reset_index(drop=True)
    if fit_rows.empty:
        raise ValueError("The fit window has no user-days")
    splits = {name: _split_data(name, features, labels, cfg) for name in EVAL_SPLITS}
    results: dict[str, Any] = {
        "config": cfg.model_dump(mode="json"),
        "splits": {name: {"first_day": d[0], "last_day": d[1]} for name, d in cfg.splits.items()},
        "fit": {"user_days": len(fit_rows), "users": int(fit_rows["user"].nunique())},
        "data": {name: data.summary for name, data in splits.items()},
        "methods": {},
    }
    curves: dict[str, dict[str, tuple[np.ndarray, np.ndarray]]] = {s: {} for s in EVAL_SPLITS}
    draws: dict[str, dict[str, np.ndarray]] = {s: {} for s in EVAL_SPLITS}
    for detector in detectors:
        per_split: dict[str, list[dict[str, Any]]] = {s: [] for s in EVAL_SPLITS}
        cis: dict[str, dict[str, tuple[float, float]]] = {}
        for i, seed in enumerate(cfg.seeds):
            detector.fit(fit_rows, seed)
            for name, data in splits.items():
                scores = np.asarray(detector.score(data.rows), dtype=float)
                metrics, ranking, masks = _point_metrics(data, scores, cfg.budgets, seed)
                per_split[name].append(metrics)
                if i == 0:
                    cis[name], draws[name][detector.name] = _bootstrap(data, ranking, masks, cfg)
                    if data.y.any():
                        precision, recall, _ = precision_recall_curve(data.y, scores)
                        curves[name][detector.name] = (recall, precision)
        results["methods"][detector.name] = {
            "stochastic": detector.stochastic,
            **{name: _summarise(per_split[name], cis[name]) for name in EVAL_SPLITS},
        }
        logger.info(
            "detector_evaluated",
            extra=fields(
                detector=detector.name,
                **{
                    f"{name}_pr_auc": results["methods"][detector.name][name]["pr_auc"]["mean"]
                    for name in EVAL_SPLITS
                },
            ),
        )
    return EvaluationRun(results, curves, draws)
