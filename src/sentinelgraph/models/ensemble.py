"""Rank-average ensemble: combine detectors without training on labels.

Scores from different detectors live on different scales (an anomaly score, a
count, a -log probability). Each member's scores are turned into percentile
ranks within each day, then averaged. A user-day ranked high by both members
ends up on top. By default every member counts the same, so no labels and no
validation data are needed; fixed weights can be given instead.
"""

from collections.abc import Sequence

import numpy as np
import pandas as pd

from sentinelgraph.models.baselines import Detector


def day_ranks(scores: np.ndarray, day: np.ndarray) -> np.ndarray:
    """Percentile rank of each score within its day (ties share the average rank)."""
    ranks: np.ndarray = (
        pd.Series(np.asarray(scores, dtype=float))
        .groupby(day)
        .rank(pct=True, method="average")
        .to_numpy()
    )
    return ranks


class RankAverage:
    """Weighted mean of the members' within-day percentile ranks.

    With no weights, every member counts the same. Weights are fixed when the
    ensemble is built; choosing them (on validation only) happens elsewhere,
    in ``evaluation/detector_suite.py``, because it needs labels.
    """

    def __init__(
        self,
        name: str,
        members: Sequence[Detector],
        weights: Sequence[float] | None = None,
    ) -> None:
        if len(members) < 2:
            raise ValueError("An ensemble needs at least two members")
        weights = [1.0] * len(members) if weights is None else [float(w) for w in weights]
        if len(weights) != len(members) or min(weights) < 0 or sum(weights) <= 0:
            raise ValueError("Need one non-negative weight per member, not all zero")
        self.name = name
        self.members = list(members)
        self.weights = weights
        self.stochastic = any(m.stochastic for m, w in zip(members, weights, strict=True) if w)

    def fit(self, train: pd.DataFrame, seed: int) -> "RankAverage":
        for member, weight in zip(self.members, self.weights, strict=True):
            if weight:
                member.fit(train, seed)
        return self

    def score(self, rows: pd.DataFrame) -> np.ndarray:
        day = rows["day"].to_numpy()
        total = np.zeros(len(rows))
        for member, weight in zip(self.members, self.weights, strict=True):
            if weight:
                total += weight * day_ranks(np.asarray(member.score(rows), dtype=float), day)
        result: np.ndarray = total / sum(self.weights)
        return result
