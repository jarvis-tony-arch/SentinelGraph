"""Ranking metrics with sample weights, fast enough to bootstrap.

Why custom code instead of sklearn inside the bootstrap loop? A cluster
bootstrap resamples *users* with replacement. That is the same as giving every
user-day a weight equal to how often its user was drawn. With the ranking sorted
once, each resample's PR-AUC and ROC-AUC become a few cumulative sums: O(n)
instead of a fresh sort. Tied scores are grouped exactly as sklearn does (one
threshold per distinct score); tests check the unweighted results equal
sklearn's ``average_precision_score`` and ``roc_auc_score``.
"""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class SortedRanking:
    """Labels sorted by descending score, with the end index of each tie group."""

    order: np.ndarray
    labels: np.ndarray
    group_ends: np.ndarray

    @classmethod
    def from_scores(cls, scores: np.ndarray, labels: np.ndarray) -> "SortedRanking":
        scores = np.asarray(scores, dtype=float)
        if np.isnan(scores).any():
            raise ValueError("scores contain NaN")
        order = np.argsort(-scores, kind="mergesort")
        sorted_scores = scores[order]
        ends = np.r_[np.flatnonzero(np.diff(sorted_scores)), len(scores) - 1]
        return cls(order, np.asarray(labels, dtype=float)[order], ends)


def _cumulative(r: SortedRanking, weights: np.ndarray | None) -> tuple[np.ndarray, np.ndarray]:
    w = np.ones(len(r.labels)) if weights is None else np.asarray(weights, float)[r.order]
    tp = np.cumsum(w * r.labels)[r.group_ends]
    fp = np.cumsum(w * (1.0 - r.labels))[r.group_ends]
    return tp, fp


def average_precision(r: SortedRanking, weights: np.ndarray | None = None) -> float:
    """PR-AUC as average precision: sum of precision at each recall step."""
    tp, fp = _cumulative(r, weights)
    positives = tp[-1] if len(tp) else 0.0
    if positives <= 0:
        return float("nan")
    flagged = tp + fp
    precision = np.divide(tp, flagged, out=np.zeros_like(tp), where=flagged > 0)
    recall_step = np.diff(np.r_[0.0, tp]) / positives
    return float(np.sum(recall_step * precision))


def roc_auc(r: SortedRanking, weights: np.ndarray | None = None) -> float:
    """Area under the ROC curve (trapezoidal, ties count half)."""
    tp, fp = _cumulative(r, weights)
    if not len(tp) or tp[-1] <= 0 or fp[-1] <= 0:
        return float("nan")
    tpr = np.r_[0.0, tp / tp[-1]]
    fpr = np.r_[0.0, fp / fp[-1]]
    return float(np.trapezoid(tpr, fpr))
