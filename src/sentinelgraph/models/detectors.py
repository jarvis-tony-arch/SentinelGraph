"""Phase 6 detector suite: LOF, ECOD, COPOD and a small autoencoder.

Every detector has the harness interface: ``fit(train, seed)`` on fit-window
user-days, then ``score(rows)`` with higher = more suspicious. None sees labels.
The tabular detectors share one preprocessing step, fitted on the fit window
only: signed ``log1p`` then standard scaling (as the Isolation Forest).

* **LOF** (``LocalOutlierFactor``, novelty mode): how much sparser a user-day's
  neighbourhood is than its neighbours' neighbourhoods.
* **ECOD** and **COPOD** (Li et al. 2022, 2020): per-feature tail
  probabilities from empirical CDFs, combined across features. PyOD's
  implementations recompute the CDFs on the training rows *plus the whole batch
  being scored*, so one user-day's score would depend on other, later
  user-days. The versions here score every row against the fit window's CDFs
  alone, which is what PyOD returns for a batch of one row; a test checks that
  against PyOD.
* **Autoencoder**: an MLP trained to reproduce its input through a narrow
  bottleneck; the anomaly score is the reconstruction error. scikit-learn's
  ``MLPRegressor``, so no deep-learning framework is needed for 26 inputs.

``CachedDetector`` remembers fitted models and scores, so one detector can sit
in several ensembles without being refitted for every one.
"""

import copy
from collections.abc import Sequence
from typing import Any, Self

import numpy as np
import pandas as pd
from scipy.stats import skew
from sklearn.neighbors import LocalOutlierFactor
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

from sentinelgraph.models.anomaly_detector import signed_log1p
from sentinelgraph.models.baselines import Detector


def _preprocess() -> Pipeline:
    return Pipeline(
        [
            ("log", FunctionTransformer(signed_log1p, feature_names_out="one-to-one")),
            ("scaler", StandardScaler()),
        ]
    )


def _sample(train: pd.DataFrame, max_rows: int, seed: int) -> pd.DataFrame:
    if len(train) <= max_rows:
        return train
    return train.sample(n=max_rows, random_state=seed)


class _Tabular:
    """Shared plumbing: feature selection and preprocessing fitted on the fit window."""

    name: str
    stochastic: bool

    def __init__(self, features: Sequence[str]) -> None:
        self.features = list(features)
        self._prep = _preprocess()

    def _fit_prep(self, train: pd.DataFrame) -> np.ndarray:
        self._prep = _preprocess()
        out: np.ndarray = self._prep.fit_transform(train[self.features].to_numpy(dtype=float))
        return out

    def _transform(self, rows: pd.DataFrame) -> np.ndarray:
        out: np.ndarray = self._prep.transform(rows[self.features].to_numpy(dtype=float))
        return out


class LOFRanking(_Tabular):
    """Local Outlier Factor in novelty mode, fitted on a seeded sample of the fit window."""

    stochastic = True  # the fit sample depends on the seed

    def __init__(
        self,
        features: Sequence[str],
        n_neighbors: int = 20,
        max_fit_rows: int = 20000,
        name: str = "lof",
    ) -> None:
        super().__init__(features)
        self.name = name
        self.n_neighbors = n_neighbors
        self.max_fit_rows = max_fit_rows
        self._model = LocalOutlierFactor(n_neighbors=n_neighbors, novelty=True)

    def fit(self, train: pd.DataFrame, seed: int) -> "LOFRanking":
        x = self._fit_prep(_sample(train, self.max_fit_rows, seed))
        self._model = LocalOutlierFactor(n_neighbors=self.n_neighbors, novelty=True, n_jobs=-1)
        self._model.fit(x)
        return self

    def score(self, rows: pd.DataFrame) -> np.ndarray:
        scores: np.ndarray = -self._model.score_samples(self._transform(rows))
        return scores


class _EmpiricalTails(_Tabular):
    """Left and right tail probabilities of each feature under the fit window's ECDF.

    For a new value ``x`` and ``n`` fit values, the left-tail ECDF is
    ``(#{fit <= x} + 1) / (n + 1)``, as if ``x`` were added to the fit sample,
    and the right tail uses ``#{fit >= x}``. Ties count in full, as in PyOD.
    """

    stochastic = False

    def __init__(self, features: Sequence[str], name: str) -> None:
        super().__init__(features)
        self.name = name
        self._sorted = np.empty((0, 0))
        self._skew_sign = np.empty(0)
        self._varies = np.empty(0, dtype=bool)

    def fit(self, train: pd.DataFrame, seed: int) -> Self:
        x = self._fit_prep(train)
        self._sorted = np.sort(x, axis=0)
        self._skew_sign = np.sign(np.nan_to_num(skew(x, axis=0)))
        # A feature with one value over the whole fit window has a step ECDF:
        # every other value would get the largest possible term. It carries no
        # information about what is usual, so it is left out (term 0).
        self._varies = self._sorted[0] < self._sorted[-1]
        return self

    @property
    def constant_features(self) -> list[str]:
        """Features with a single value on the fit window; their term is always 0."""
        return [f for f, v in zip(self.features, self._varies, strict=True) if not v]

    def _tails(self, rows: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        x = self._transform(rows)
        n = self._sorted.shape[0]
        left = np.empty_like(x)
        right = np.empty_like(x)
        for j in range(x.shape[1]):
            col = self._sorted[:, j]
            left[:, j] = np.searchsorted(col, x[:, j], side="right")
            right[:, j] = n - np.searchsorted(col, x[:, j], side="left")
        u_left = -np.log((left + 1) / (n + 1))
        u_right = -np.log((right + 1) / (n + 1))
        # The skewed tail of each feature: left for negative skew, right for positive.
        s = self._skew_sign
        u_skew = u_left * -1 * np.sign(s - 1) + u_right * np.sign(s + 1)
        dead = ~self._varies
        u_left[:, dead] = u_right[:, dead] = u_skew[:, dead] = 0.0
        return u_left, u_right, u_skew

    def contributions(self, rows: pd.DataFrame) -> np.ndarray:
        """Per-feature terms, one column per feature; each row sums to its score."""
        raise NotImplementedError

    def score(self, rows: pd.DataFrame) -> np.ndarray:
        scores: np.ndarray = self.contributions(rows).sum(axis=1)
        return scores

    @property
    def n_fit(self) -> int:
        """Number of fit-window rows the CDFs were built from."""
        return int(self._sorted.shape[0])

    def tail_probabilities(self, rows: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        """Share of fit-window values at or below / at or above each value (smoothed)."""
        u_left, u_right, _ = self._tails(rows)
        return np.exp(-u_left), np.exp(-u_right)


class ECODRanking(_EmpiricalTails):
    """ECOD: sum over features of the most extreme tail probability."""

    def __init__(self, features: Sequence[str], name: str = "ecod") -> None:
        super().__init__(features, name)

    def contributions(self, rows: pd.DataFrame) -> np.ndarray:
        u_left, u_right, u_skew = self._tails(rows)
        out: np.ndarray = np.maximum(u_skew, np.maximum(u_left, u_right))
        return out


class COPODRanking(_EmpiricalTails):
    """COPOD: copula-based; the skewed tail or the mean of both tails, summed over features."""

    def __init__(self, features: Sequence[str], name: str = "copod") -> None:
        super().__init__(features, name)

    def contributions(self, rows: pd.DataFrame) -> np.ndarray:
        u_left, u_right, u_skew = self._tails(rows)
        out: np.ndarray = np.maximum(u_skew, (u_left + u_right) / 2)
        return out


class AutoencoderRanking(_Tabular):
    """A small bottleneck MLP that reconstructs its input; score = mean squared error."""

    stochastic = True

    def __init__(
        self,
        features: Sequence[str],
        hidden: Sequence[int] = (16, 4, 16),
        max_iter: int = 200,
        max_fit_rows: int = 20000,
        name: str = "autoencoder",
    ) -> None:
        super().__init__(features)
        self.name = name
        self.hidden = tuple(hidden)
        self.max_iter = max_iter
        self.max_fit_rows = max_fit_rows
        self._model = MLPRegressor(hidden_layer_sizes=self.hidden)

    def fit(self, train: pd.DataFrame, seed: int) -> "AutoencoderRanking":
        x = self._fit_prep(_sample(train, self.max_fit_rows, seed))
        self._model = MLPRegressor(
            hidden_layer_sizes=self.hidden,
            activation="tanh",
            max_iter=self.max_iter,
            early_stopping=True,
            random_state=seed,
        )
        self._model.fit(x, x)
        return self

    def score(self, rows: pd.DataFrame) -> np.ndarray:
        x = self._transform(rows)
        error: np.ndarray = np.mean((self._model.predict(x) - x) ** 2, axis=1)
        return error


def _fingerprint(frame: pd.DataFrame) -> tuple[int, int]:
    keys = frame[["day", "user"]] if {"day", "user"} <= set(frame.columns) else frame
    return len(frame), int(pd.util.hash_pandas_object(keys, index=False).sum())


class CachedDetector:
    """Wraps a detector; refits and rescoring of the same data are served from memory.

    The key is the seed and a fingerprint of the rows, so a different fit
    window or seed is always fitted afresh.
    """

    def __init__(self, inner: Detector) -> None:
        self.inner = inner
        self.name = inner.name
        self.stochastic = inner.stochastic
        self._fits: dict[tuple[Any, ...], Detector] = {}
        self._scores: dict[tuple[Any, ...], np.ndarray] = {}
        self._key: tuple[Any, ...] = ()

    def fit(self, train: pd.DataFrame, seed: int) -> "CachedDetector":
        self._key = (seed, *_fingerprint(train))
        if self._key not in self._fits:
            self._fits[self._key] = copy.deepcopy(self.inner.fit(train, seed))
        return self

    def score(self, rows: pd.DataFrame) -> np.ndarray:
        key = (*self._key, *_fingerprint(rows))
        if key not in self._scores:
            self._scores[key] = np.asarray(self._fits[self._key].score(rows), dtype=float)
        return self._scores[key]
