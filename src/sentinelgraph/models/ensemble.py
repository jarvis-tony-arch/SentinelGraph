"""Rank-average ensemble: combine detectors without training on labels.

Scores from different detectors live on different scales (an anomaly score, a
count, a -log probability). Each member's scores are turned into percentile
ranks within each day, then averaged. A user-day ranked high by both members
ends up on top. Nothing is weighted or tuned, so no labels and no validation
data are needed.
"""

from collections.abc import Sequence

import numpy as np
import pandas as pd

from sentinelgraph.models.baselines import Detector


class RankAverage:
    """Mean of the members' within-day percentile ranks."""

    def __init__(self, name: str, members: Sequence[Detector]) -> None:
        if len(members) < 2:
            raise ValueError("An ensemble needs at least two members")
        self.name = name
        self.members = list(members)
        self.stochastic = any(m.stochastic for m in self.members)

    def fit(self, train: pd.DataFrame, seed: int) -> "RankAverage":
        for member in self.members:
            member.fit(train, seed)
        return self

    def score(self, rows: pd.DataFrame) -> np.ndarray:
        day = rows["day"].to_numpy()
        ranks = [
            pd.Series(np.asarray(m.score(rows), dtype=float))
            .groupby(day)
            .rank(pct=True, method="average")
            .to_numpy()
            for m in self.members
        ]
        result: np.ndarray = np.mean(ranks, axis=0)
        return result
