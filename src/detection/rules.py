"""Rule-based (threshold) detections."""

from typing import Any

import pandas as pd

from src.config.settings import FAILED_LOGIN_THRESHOLD, SEVERITY_THRESHOLDS, STATUS_FAIL


def classify_severity(failed_logins: int) -> str | None:
    """Map a failed-login count to a severity level, or ``None`` if benign."""
    for severity, minimum in sorted(
        SEVERITY_THRESHOLDS.items(), key=lambda item: item[1], reverse=True
    ):
        if failed_logins >= minimum:
            return severity
    return None


def detect_failed_login_alerts(
    df: pd.DataFrame, threshold: int = FAILED_LOGIN_THRESHOLD
) -> list[dict[str, Any]]:
    """Raise one alert per user whose failed logins reach ``threshold``.

    Alerts are sorted from most to least failed logins.
    """
    failed_counts = df.loc[df["status"] == STATUS_FAIL, "source_user"].value_counts()
    alerts = []
    for user, count in failed_counts[failed_counts >= threshold].items():
        alerts.append(
            {
                "rule": "excessive_failed_logins",
                "severity": classify_severity(int(count)) or "MEDIUM",
                "user": str(user),
                "failed_logins": int(count),
                "reason": f"Exceeded failed login threshold ({threshold})",
            }
        )
    return alerts
