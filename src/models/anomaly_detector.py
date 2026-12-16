"""Isolation Forest based anomaly detection over user features."""

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

from src.config.settings import CONTAMINATION, MODEL_FEATURES, N_ESTIMATORS, RANDOM_STATE
from src.utils.logging_utils import get_logger

logger = get_logger(__name__)


def build_model(
    contamination: float = CONTAMINATION,
    n_estimators: int = N_ESTIMATORS,
    random_state: int = RANDOM_STATE,
) -> Pipeline:
    """Create the detection pipeline: log1p -> standard scaling -> Isolation Forest.

    Authentication counts are heavily right-skewed, so a log transform is
    applied before scaling to stop a few very busy accounts dominating.
    """
    return Pipeline(
        steps=[
            ("log", FunctionTransformer(np.log1p, feature_names_out="one-to-one")),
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
    contamination: float = CONTAMINATION,
    features: list[str] = MODEL_FEATURES,
) -> Pipeline:
    """Fit the anomaly detection pipeline on ``user_features``."""
    if len(user_features) < 2:
        raise ValueError("At least two users are required to train the model.")
    model = build_model(contamination=contamination)
    model.fit(user_features[features])
    logger.info(
        "Trained Isolation Forest on %d users x %d features (contamination=%.3f)",
        len(user_features),
        len(features),
        contamination,
    )
    return model


def score_users(
    model: Pipeline,
    user_features: pd.DataFrame,
    features: list[str] = MODEL_FEATURES,
) -> pd.DataFrame:
    """Return a copy of ``user_features`` with model output columns added.

    * ``anomaly_score`` - higher means more anomalous.
    * ``is_anomaly`` - ``True`` for users the model flags as outliers.

    The result is sorted by ``anomaly_score`` descending.
    """
    X = user_features[features]
    scored = user_features.copy()
    scored["anomaly_score"] = -model.score_samples(X)
    scored["is_anomaly"] = model.predict(X) == -1
    return scored.sort_values("anomaly_score", ascending=False, ignore_index=True)


def save_model(model: Pipeline, path: Path) -> None:
    """Persist a trained pipeline with joblib."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, path)
    logger.info("Saved model to %s", path)


def load_model(path: Path) -> Pipeline:
    """Load a pipeline saved by :func:`save_model`."""
    return joblib.load(path)
