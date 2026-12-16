"""User-level behavioural feature engineering."""

import pandas as pd

from src.config.settings import RISK_WEIGHTS, STATUS_FAIL, STATUS_SUCCESS
from src.utils.logging_utils import get_logger

logger = get_logger(__name__)


def build_user_features(df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate authentication events into one row of features per source user.

    Columns produced:
        total_events, success_events, failed_events, failure_rate (%),
        unique_source_computers, unique_destination_computers,
        unique_authentication_types, unique_logon_types,
        cross_user_events (authenticating as a different account),
        active_time_span (seconds between first and last event),
        risk_score (weighted heuristic, see ``RISK_WEIGHTS``).
    """
    events = df.assign(
        is_success=df["status"].eq(STATUS_SUCCESS),
        is_failed=df["status"].eq(STATUS_FAIL),
        is_cross_user=df["source_user"].ne(df["destination_user"]),
    )

    features = events.groupby("source_user").agg(
        total_events=("status", "size"),
        success_events=("is_success", "sum"),
        failed_events=("is_failed", "sum"),
        unique_source_computers=("source_computer", "nunique"),
        unique_destination_computers=("destination_computer", "nunique"),
        unique_authentication_types=("authentication_type", "nunique"),
        unique_logon_types=("logon_type", "nunique"),
        cross_user_events=("is_cross_user", "sum"),
        first_seen=("timestamp", "min"),
        last_seen=("timestamp", "max"),
    )

    int_cols = ["success_events", "failed_events", "cross_user_events"]
    features[int_cols] = features[int_cols].astype("int64")
    features["active_time_span"] = features["last_seen"] - features["first_seen"]
    features["failure_rate"] = features["failed_events"] / features["total_events"] * 100
    features["risk_score"] = sum(
        features[column] * weight for column, weight in RISK_WEIGHTS.items()
    )

    features = features.drop(columns=["first_seen", "last_seen"]).reset_index()
    logger.info("Built %d features for %d users", features.shape[1] - 1, len(features))
    return features
