"""Isolation Forest anomaly detection over user features."""

from collections.abc import Sequence
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

from sentinelgraph.config.settings import DEFAULT_MODEL_FEATURES
from sentinelgraph.utils.logging_utils import fields, get_logger

logger = get_logger(__name__)


def signed_log1p(x: np.ndarray) -> np.ndarray:
    """``log1p`` for counts, mirrored for signed features such as z-scores."""
    out: np.ndarray = np.sign(x) * np.log1p(np.abs(x))
    return out


def build_model(
    contamination: float = 0.02,
    n_estimators: int = 200,
    random_state: int = 42,
) -> Pipeline:
    """Create the detection pipeline: signed log1p -> standard scaling -> Isolation Forest.

    Design choices:
    * Isolation Forest isolates points with random splits; outliers need fewer
      splits. It needs no labels and copes with mixed-scale features.
    * Authentication counts are heavily right-skewed, so ``log1p`` stops a few
      very busy accounts dominating the scaled feature space. It is mirrored
      for negative values (z-scores), and unchanged for counts.
    * Bundling all steps in one sklearn ``Pipeline`` means one object to save,
      and the scaler can never be applied with statistics from other data.
    """
    return Pipeline(
        steps=[
            ("log", FunctionTransformer(signed_log1p, feature_names_out="one-to-one")),
            ("scaler", StandardScaler()),
            (
                "model",
                IsolationForest(
                    contamination=contamination,
                    n_estimators=n_estimators,
                    random_state=random_state,
                    n_jobs=-1,
                ),
            ),
        ]
    )


def train_anomaly_detector(
    user_features: pd.DataFrame,
    features: Sequence[str] = DEFAULT_MODEL_FEATURES,
    contamination: float = 0.02,
    n_estimators: int = 200,
    random_state: int = 42,
) -> Pipeline:
    """Fit the anomaly detection pipeline on ``user_features``."""
    if len(user_features) < 2:
        raise ValueError("At least two users are required to train the model.")
    model = build_model(contamination, n_estimators, random_state)
    model.fit(user_features[list(features)])
    logger.info(
        "model_trained",
        extra=fields(users=len(user_features), features=len(features), contamination=contamination),
    )
    return model


def score_users(
    model: Pipeline,
    user_features: pd.DataFrame,
    features: Sequence[str] = DEFAULT_MODEL_FEATURES,
) -> pd.DataFrame:
    """Return a copy of ``user_features`` with model output columns added.

    * ``anomaly_score``: higher means more anomalous (negated sklearn score).
    * ``is_anomaly``: ``True`` for users the model flags as outliers.

    The result is sorted by ``anomaly_score``, highest first.
    """
    X = user_features[list(features)]
    scored = user_features.copy()
    scored["anomaly_score"] = -model.score_samples(X)
    scored["is_anomaly"] = model.predict(X) == -1
    return scored.sort_values("anomaly_score", ascending=False, ignore_index=True)


def save_model(model: Pipeline, path: Path) -> None:
    """Persist a trained pipeline with joblib."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, path)
    logger.info("model_saved", extra=fields(path=path))


def load_model(path: Path) -> Pipeline:
    """Load a pipeline saved by :func:`save_model`.

    joblib uses pickle: only load files you created yourself.
    """
    model: Pipeline = joblib.load(path)
    return model
