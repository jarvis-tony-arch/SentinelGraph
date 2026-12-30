"""Baseline detectors for the Phase 3 harness, behind one interface.

Every detector ranks user-days: higher score = more suspicious. None of them
sees labels (this module may not import ``sentinelgraph.labels``; a test checks
it). ``fit`` receives only fit-window rows.

The heuristic baselines are what an analyst could do with a one-line query.
A learned detector that cannot beat them is not worth its complexity.
"""

from collections.abc import Sequence
from typing import Protocol

import numpy as np
import pandas as pd

from sentinelgraph.config.settings import DEFAULT_MODEL_FEATURES
from sentinelgraph.models.anomaly_detector import build_model


class Detector(Protocol):
    """Common interface: fit on the fit window, then score any user-days."""

    name: str
    stochastic: bool

    def fit(self, train: pd.DataFrame, seed: int) -> "Detector": ...

    def score(self, rows: pd.DataFrame) -> np.ndarray: ...


class RandomRanking:
    """Uniform random scores: the floor every method must clear."""

    name = "random"
    stochastic = True

    def __init__(self) -> None:
        self._rng = np.random.default_rng(0)

    def fit(self, train: pd.DataFrame, seed: int) -> "RandomRanking":
        self._rng = np.random.default_rng(seed)
        return self

    def score(self, rows: pd.DataFrame) -> np.ndarray:
        return self._rng.random(len(rows))


class ColumnRanking:
    """Rank by one feature column. No fitting: a pure heuristic."""

    stochastic = False

    def __init__(self, name: str, column: str) -> None:
        self.name = name
        self.column = column

    def fit(self, train: pd.DataFrame, seed: int) -> "ColumnRanking":
        return self

    def score(self, rows: pd.DataFrame) -> np.ndarray:
        return rows[self.column].to_numpy(dtype=float)


class IsolationForestRanking:
    """The Phase 1 pipeline (log1p, scaling, Isolation Forest) on user-day features.

    The scaler and forest are fitted on fit-window rows only; the anomaly score
    (negated ``score_samples``) is used as a ranking, so contamination does not
    affect it.
    """

    stochastic = True

    def __init__(
        self,
        features: Sequence[str] = DEFAULT_MODEL_FEATURES,
        contamination: float = 0.02,
        n_estimators: int = 200,
        name: str = "isolation_forest",
    ) -> None:
        self.name = name
        self.features = list(features)
        self.contamination = contamination
        self.n_estimators = n_estimators
        self._model = build_model(contamination, n_estimators)

    def fit(self, train: pd.DataFrame, seed: int) -> "IsolationForestRanking":
        self._model = build_model(self.contamination, self.n_estimators, random_state=seed)
        self._model.fit(train[self.features])
        return self

    def score(self, rows: pd.DataFrame) -> np.ndarray:
        scores: np.ndarray = -self._model.score_samples(rows[self.features])
        return scores


def baseline_detectors(
    features: Sequence[str] = DEFAULT_MODEL_FEATURES,
    contamination: float = 0.02,
    n_estimators: int = 200,
) -> list[Detector]:
    """The Phase 3 baselines, in report order."""
    return [
        RandomRanking(),
        ColumnRanking("failed_logins", "failed_events"),
        ColumnRanking("distinct_destinations", "unique_destination_computers"),
        ColumnRanking("first_seen_destinations", "first_seen_destinations"),
        IsolationForestRanking(features, contamination, n_estimators),
    ]
