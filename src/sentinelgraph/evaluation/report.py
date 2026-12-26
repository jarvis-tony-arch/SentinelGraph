"""Dataset statistics and the human-readable security report."""

from typing import Any

import pandas as pd

from sentinelgraph.config.settings import STATUS_FAIL

TOP_N = 10


def dataset_summary(df: pd.DataFrame, top_n: int = TOP_N) -> dict[str, Any]:
    """Compute descriptive statistics for a set of authentication events."""
    failed = df[df["status"] == STATUS_FAIL]
    return {
        "total_events": len(df),
        "time_range": [int(df["timestamp"].min()), int(df["timestamp"].max())],
        "unique_source_users": int(df["source_user"].nunique()),
        "unique_destination_users": int(df["destination_user"].nunique()),
        "unique_source_computers": int(df["source_computer"].nunique()),
        "unique_destination_computers": int(df["destination_computer"].nunique()),
        "authentication_types": _counts(df["authentication_type"]),
        "status": _counts(df["status"]),
        "top_source_users": _counts(df["source_user"], top_n),
        "top_destination_users": _counts(df["destination_user"], top_n),
        "top_source_computers": _counts(df["source_computer"], top_n),
        "top_destination_computers": _counts(df["destination_computer"], top_n),
        "top_failed_login_users": _counts(failed["source_user"], top_n),
    }


def _counts(series: pd.Series, top_n: int | None = None) -> dict[str, int]:
    counts = series.value_counts()
    if top_n is not None:
        counts = counts.head(top_n)
    return {str(k): int(v) for k, v in counts.items()}


def format_report(
    summary: dict[str, Any],
    alerts: list[dict[str, Any]],
    anomalies: pd.DataFrame,
    evaluation: dict[str, Any] | None = None,
) -> str:
    """Render a plain-text security report."""
    width = 64
    lines: list[str] = []
    add = lines.append

    def section(title: str) -> None:
        add("")
        add(title)
        add("-" * width)

    def table(mapping: dict[str, int]) -> None:
        if not mapping:
            add("  (none)")
        for key, value in mapping.items():
            add(f"  {key:<40} {value:>10,}")

    add("=" * width)
    add("SentinelGraph Security Report".center(width))
    add("=" * width)

    section("Dataset overview")
    add(f"  Total authentication events     {summary['total_events']:>12,}")
    time_range = f"{summary['time_range'][0]} - {summary['time_range'][1]}"
    add(f"  Time range (seconds)            {time_range:>12}")
    add(f"  Unique source users             {summary['unique_source_users']:>12,}")
    add(f"  Unique destination users        {summary['unique_destination_users']:>12,}")
    add(f"  Unique source computers         {summary['unique_source_computers']:>12,}")
    add(f"  Unique destination computers    {summary['unique_destination_computers']:>12,}")

    section("Authentication types")
    table(summary["authentication_types"])
    section("Login status")
    table(summary["status"])
    section("Top source users")
    table(summary["top_source_users"])
    section("Top source computers")
    table(summary["top_source_computers"])
    section("Top destination computers")
    table(summary["top_destination_computers"])
    section("Top failed-login users")
    table(summary["top_failed_login_users"])

    section(f"Rule-based alerts ({len(alerts)})")
    if not alerts:
        add("  No users exceeded the failed-login threshold.")
    for alert in alerts:
        add(
            f"  [{alert['severity']:<8}] {alert['user']:<28} "
            f"{alert['failed_logins']:>5} failed logins"
        )

    section(f"ML anomalies - Isolation Forest ({len(anomalies)})")
    if anomalies.empty:
        add("  No anomalous users detected.")
    else:
        cols = ["source_user", "anomaly_score", "failed_events", "unique_destination_computers"]
        add(anomalies[cols].head(TOP_N).to_string(index=False))

    if evaluation:
        section("In-sample sanity check vs red-team labels (NOT a held-out evaluation)")
        for key, value in evaluation.items():
            if isinstance(value, float):
                add(f"  {key:<32} {value:>10.4f}")
            elif isinstance(value, list):
                add(f"  {key:<32} {', '.join(value) if value else '(none)'}")
            else:
                add(f"  {key:<32} {value!s:>10}")

    add("")
    add("=" * width)
    return "\n".join(lines)
