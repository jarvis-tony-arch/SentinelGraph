"""Turn an alert's structured evidence into a retrieval query.

Evidence is what the detector and the logs show: the alert's top reasons
(feature and direction), its authentication types, logon types and Kerberos
ticket requests, the kind of account, and the lateral-movement path. Each
piece becomes a fixed phrase, and the query is those phrases in order.

The phrases describe *observations* in security vocabulary ("logons to
many remote computers this account never accessed before"). They never
name an ATT&CK technique or ID, so retrieval, not the query template, has to
make the link. The phrases were written once from the feature definitions
and were not tuned on the gold set.
"""

from collections.abc import Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import pandas as pd

# One phrase per feature, for a reason in the "high" direction. "Low"
# reasons (unusually little of something) rarely point at a technique and
# are left out of the query.
FEATURE_PHRASES: dict[str, str] = {
    "total_events": "unusually high volume of authentication events",
    "success_events": "many successful logons",
    "failed_events": "many failed authentication attempts",
    "failure_rate": "a high share of logon attempts failed",
    "cross_user_events": (
        "authenticating as a different account than the logged-on user, using another "
        "user's credentials"
    ),
    "failure_burst_max": "many failed logons within a few minutes",
    "active_time_span": "account active over an unusually long part of the day",
    "off_hours_share": "activity at hours this account does not normally work",
    "night_share": "logons in the middle of the night",
    "day_type_volume_ratio": "much more activity than usual for this day of the week",
    "burstiness": "activity concentrated in a short burst",
    "active_buckets": "activity spread over many periods of the day",
    "first_seen_destinations": "logons to many remote computers this account never accessed before",
    "first_seen_auth_types": "an authentication protocol this account never used before",
    "first_seen_src_dst_pairs": (
        "new connections from source computers to destination computers never used together"
    ),
    "rare_destinations": "access to servers that almost no other user accesses",
    "unique_destination_computers": "authentication to many different remote systems",
    "unique_source_computers": "the same account used from many different computers",
    "unique_authentication_types": "several different authentication protocols",
    "unique_logon_types": "several different logon types",
    "destination_entropy": "access spread across many hosts in the network",
    "ntlm_share": "NTLM authentication instead of Kerberos",
    "z_total_events": "authentication volume far above this account's own history",
    "z_unique_destinations": "far more hosts than this account usually accesses",
    "z_failed_events": "far more failed logons than this account usually has",
    "peer_destination_deviation": (
        "accesses many more hosts than peer accounts that share its usual computer"
    ),
}

AUTH_TYPE_PHRASES = {
    "NTLM": "NTLM authentication",
    "Kerberos": "Kerberos authentication",
    "Negotiate": "Negotiate authentication",
    "MICROSOFT_AUTHENTICATION_PACKAGE_V1_0": "MSV1_0 authentication package with local credentials",
}
LOGON_TYPE_PHRASES = {
    "Network": "network logon to a remote computer (logon type 3)",
    "Interactive": "interactive logon at the console (logon type 2)",
    "RemoteInteractive": "remote desktop logon (logon type 10)",
    "Batch": "batch logon used by scheduled jobs (logon type 4)",
    "Service": "service logon by a Windows service (logon type 5)",
    "NewCredentials": "logon with explicitly supplied alternate credentials (logon type 9)",
    "NetworkCleartext": "network logon with a cleartext password (logon type 8)",
    "CachedInteractive": "logon with cached domain credentials (logon type 11)",
    "Unlock": "workstation unlock (logon type 7)",
}
ORIENTATION_PHRASES = {
    "TGS": "Kerberos service ticket requests",
    "TGT": "Kerberos ticket-granting ticket requests",
}
ACCOUNT_PHRASES = {
    "machine": "a computer account (name ending in $)",
    "anonymous": "ANONYMOUS LOGON null session",
    "local": "a local account on the computer rather than a domain account",
    "system": "a built-in system account",
    "service": "a service account",
}


@dataclass
class Evidence:
    """The structured evidence behind one alert."""

    reasons: list[tuple[str, str]] = field(default_factory=list)  # (feature, "high"/"low")
    auth_types: list[str] = field(default_factory=list)
    logon_types: list[str] = field(default_factory=list)
    orientations: list[str] = field(default_factory=list)
    account: str | None = None  # a key of ACCOUNT_PHRASES, None for an ordinary user
    path_hops: int = 0  # machine-to-machine hops on the alert's lateral-movement path
    path_hosts: int = 0  # distinct computers on that path
    success_after_failures: bool = False

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Evidence":
        data = dict(data)
        data["reasons"] = [tuple(r) for r in data.get("reasons", [])]
        return cls(**data)


def _unknown(kind: str, value: str, known: dict[str, str]) -> str:
    raise ValueError(f"Unknown {kind} {value!r}; known: {', '.join(sorted(known))}")


def build_query(evidence: Evidence) -> str:
    """The retrieval query for ``evidence``: one phrase per piece, in order."""
    parts: list[str] = []
    for feature, direction in evidence.reasons:
        if feature not in FEATURE_PHRASES:
            _unknown("feature", feature, FEATURE_PHRASES)
        if direction == "high":
            parts.append(FEATURE_PHRASES[feature])
    for values, phrases, kind in (
        (evidence.logon_types, LOGON_TYPE_PHRASES, "logon type"),
        (evidence.auth_types, AUTH_TYPE_PHRASES, "authentication type"),
        (evidence.orientations, ORIENTATION_PHRASES, "orientation"),
    ):
        for v in values:
            if v not in phrases:
                _unknown(kind, v, phrases)
            parts.append(phrases[v])
    if evidence.account is not None:
        if evidence.account not in ACCOUNT_PHRASES:
            _unknown("account kind", evidence.account, ACCOUNT_PHRASES)
        parts.append("activity by " + ACCOUNT_PHRASES[evidence.account])
    if evidence.success_after_failures:
        parts.append("a successful logon right after repeated failures")
    if evidence.path_hops >= 2:
        hosts = max(evidence.path_hosts, evidence.path_hops + 1)
        parts.append(
            f"a chain of {evidence.path_hops} logons moving from computer to computer "
            f"across {hosts} hosts"
        )
    elif evidence.path_hops == 1:
        parts.append("a logon from one computer to a new remote computer")
    parts = list(dict.fromkeys(parts))
    return ". ".join(p[0].upper() + p[1:] for p in parts) + ("." if parts else "")


def _top_values(series: pd.Series, known: dict[str, str], limit: int) -> list[str]:
    counts = series[series.isin(list(known))].value_counts()
    return [str(v) for v in counts.index[:limit]]


def evidence_from_events(
    reasons: Sequence[tuple[str, str]],
    events: pd.DataFrame,
    account_type: str | None = None,
    path_hops: int = 0,
    path_hosts: int = 0,
    limit: int = 3,
) -> Evidence:
    """Evidence for one user-day from its explanation and its own events.

    ``events`` are the user's authentication events that day (the Parquet
    columns). The most frequent authentication types, logon types and ticket
    requests are kept (up to ``limit`` each). ``success_after_failures`` is
    set when a success follows at least three failures in a row.
    """
    status = events["status"].astype(str).tolist() if "status" in events else []
    streak, after = 0, False
    for s in status:
        if s == "Fail":
            streak += 1
        else:
            after = after or streak >= 3
            streak = 0
    account = account_type if account_type in ACCOUNT_PHRASES else None
    return Evidence(
        reasons=list(reasons),
        auth_types=_top_values(events["authentication_type"], AUTH_TYPE_PHRASES, limit),
        logon_types=_top_values(events["logon_type"], LOGON_TYPE_PHRASES, limit),
        orientations=_top_values(events["authentication_orientation"], ORIENTATION_PHRASES, limit),
        account=account,
        path_hops=path_hops,
        path_hosts=path_hosts,
        success_after_failures=after,
    )


def evidence_for_user_day(
    reasons: Sequence[tuple[str, str]], parquet_dir: Path, user: str, day: int
) -> Evidence:
    """:func:`evidence_from_events` on the user's events of ``day`` from Parquet."""
    import pyarrow.dataset as ds

    from sentinelgraph.ingest.dataset import auth_dataset

    flt = (ds.field("day") == day) & (ds.field("source_user") == user)
    mine: pd.DataFrame = auth_dataset(parquet_dir).to_table(filter=flt).to_pandas()
    if mine.empty:
        raise ValueError(f"No events for {user} on day {day}")
    mine = mine.sort_values("timestamp", kind="stable")
    kind = str(mine["source_account_type"].iloc[0])
    return evidence_from_events(reasons, mine, account_type=kind if kind != "user" else None)
