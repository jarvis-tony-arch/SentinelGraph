"""Rule-based (threshold) detections.

These are deliberately simple and transparent. From Phase 3 on, rules like
this serve as baselines the learned detectors must beat.
"""

from collections.abc import Mapping
from typing import Any

import pandas as pd

from sentinelgraph.config.settings import STATUS_FAIL

DEFAULT_SEVERITY_THRESHOLDS: Mapping[str, int] = {"CRITICAL": 20, "HIGH": 10, "MEDIUM": 5}


def classify_severity(
    failed_logins: int, thresholds: Mapping[str, int] = DEFAULT_SEVERITY_THRESHOLDS
) -> str | None:
    """Map a failed-login count to the highest matching severity, or ``None``."""
    for severity, minimum in sorted(thresholds.items(), key=lambda item: item[1], reverse=True):
        if failed_logins >= minimum:
            return severity
    return None


def detect_failed_login_alerts(
    df: pd.DataFrame,
    threshold: int = 5,
    severity_thresholds: Mapping[str, int] = DEFAULT_SEVERITY_THRESHOLDS,
) -> list[dict[str, Any]]:
    """Raise one alert per user whose failed logins reach ``threshold``.

    Security rationale: bursts of failures suggest password guessing or use of
    stolen, stale credentials. Alerts are sorted by failed-login count, highest
    first.
    """
    failed_counts = df.loc[df["status"] == STATUS_FAIL, "source_user"].value_counts()
    alerts = []
    for user, count in failed_counts[failed_counts >= threshold].items():
        severity = classify_severity(int(count), severity_thresholds)
        alerts.append(
            {
                "rule": "excessive_failed_logins",
                # The alert threshold may sit below the lowest severity band.
                "severity": severity or "LOW",
                "user": str(user),
                "failed_logins": int(count),
                "reason": f"Exceeded failed login threshold ({threshold})",
            }
        )
    return alerts
