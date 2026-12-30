"""User-level behavioural features.

Known limitation (fixed in Phases 3-4): features aggregate over the whole input
window, so a user's score can depend on events after the moment we would want
to alert. Proper per-day, past-only features replace this.
"""

from collections.abc import Mapping

import pandas as pd

from sentinelgraph.config.settings import STATUS_FAIL, STATUS_SUCCESS
from sentinelgraph.utils.logging_utils import fields, get_logger

logger = get_logger(__name__)

DEFAULT_RISK_WEIGHTS: Mapping[str, float] = {
    "failed_events": 5.0,
    "failure_rate": 2.0,
    "unique_source_computers": 3.0,
}


def build_user_features(
    df: pd.DataFrame, risk_weights: Mapping[str, float] = DEFAULT_RISK_WEIGHTS
) -> pd.DataFrame:
    """Aggregate authentication events into one row of features per source user.

    Columns produced (security rationale in brackets):
        total_events, success_events, failed_events [activity volume];
        failure_rate in % [password guessing, stale credentials];
        unique_source_computers [credentials used from many machines];
        unique_destination_computers [lateral movement];
        unique_authentication_types, unique_logon_types [unusual protocols];
        cross_user_events [authenticating as another account: credential theft];
        active_time_span in seconds [how long the account was active];
        risk_score [weighted heuristic for analysts, not a model input].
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
        (features[column] * weight for column, weight in risk_weights.items()),
        start=pd.Series(0.0, index=features.index),
    )

    features = features.drop(columns=["first_seen", "last_seen"]).reset_index()
    logger.info(
        "user_features_built", extra=fields(users=len(features), columns=features.shape[1] - 1)
    )
    return features
