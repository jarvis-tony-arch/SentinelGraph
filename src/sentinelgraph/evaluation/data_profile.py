"""Profile the ingested data and the red-team labels.

This is the evidence base for ``docs/DATA_CARD.md`` and the study-window
choice. It answers:

* How big is the data, per day and per account type? How common is ``?``?
* What does the red team look like: events, users, days, computers?
* For each account-filtering policy, how many users and user-days remain,
  and how many of them are red-team positives (the class balance)?
* Do red-team events appear verbatim in the auth log?

It lives under ``evaluation`` because it reads labels; detection code must
never import it.
"""

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd

from sentinelgraph.ingest.chunked import SECONDS_PER_DAY
from sentinelgraph.ingest.dataset import available_days, iter_auth_batches
from sentinelgraph.labels.redteam import load_redteam_parquet
from sentinelgraph.utils.logging_utils import fields, get_logger

logger = get_logger(__name__)

# Which source-account types each policy keeps.
POLICIES: dict[str, tuple[str, ...]] = {
    "all_accounts": ("user", "machine", "anonymous", "system", "other"),
    "exclude_machine_anonymous": ("user", "system", "other"),
    "users_only": ("user",),
}
UNKNOWN_VALUE = "?"
_PROFILE_COLUMNS = [
    "timestamp",
    "source_user",
    "source_computer",
    "destination_computer",
    "authentication_type",
    "logon_type",
    "authentication_orientation",
    "status",
    "source_account_type",
]
_UNKNOWN_COLUMNS = [
    "source_computer",
    "destination_computer",
    "authentication_type",
    "logon_type",
    "authentication_orientation",
]


@dataclass
class _Accumulator:
    events: int = 0
    failures: int = 0

    def __post_init__(self) -> None:
        self.per_day: dict[int, dict[str, Any]] = {}
        self.accounts: dict[str, set[str]] = {}
        self.events_by_type: dict[str, int] = {}
        self.unknown: dict[str, int] = dict.fromkeys(_UNKNOWN_COLUMNS, 0)
        self.computers: set[str] = set()
        self.user_days_by_type: dict[str, int] = {}
        self.redteam_user_days: set[tuple[str, int]] = set()
        self.redteam_matched = 0


def build_profile(parquet_dir: Path, batch_rows: int = 1_000_000) -> dict[str, Any]:
    """Compute the data profile.

    Auth data is streamed one day at a time, in batches of ``batch_rows``, so
    memory stays bounded even for LANL days with tens of millions of events.
    """
    redteam = load_redteam_parquet(parquet_dir)
    rt_users = set(redteam["user"])
    rt_keys = redteam[["timestamp", "user", "source_computer", "destination_computer"]]
    rt_days = sorted(int(d) for d in redteam["day"].unique())
    days = available_days(parquet_dir)

    acc = _Accumulator()
    for day in days:
        today = _DayState(rt_keys[redteam["day"] == day].reset_index(drop=True))
        for batch in iter_auth_batches(parquet_dir, day, _PROFILE_COLUMNS, batch_rows):
            _accumulate_batch(acc, today, batch, rt_users)
        _close_day(acc, today, day)
        logger.debug("profile_day", extra=fields(day=day, events=today.events))

    profile = {
        "auth": _auth_section(acc, days),
        "redteam": _redteam_section(redteam, days),
        "policies": _policy_section(acc, redteam, rt_users),
        "window": {
            "first_auth_day": days[0] if days else None,
            "last_auth_day": days[-1] if days else None,
            "first_redteam_day": rt_days[0] if rt_days else None,
            "last_redteam_day": rt_days[-1] if rt_days else None,
            "days_of_history_before_first_redteam_day": (
                rt_days[0] - days[0] if days and rt_days else None
            ),
        },
    }
    profile["redteam"]["events_matched_exactly_in_auth"] = acc.redteam_matched
    return profile


class _DayState:
    """Per-day running totals, combined across batches."""

    def __init__(self, rt_keys: pd.DataFrame) -> None:
        self.events = 0
        self.failures = 0
        self.accounts_by_type: dict[str, set[str]] = {}
        self.redteam_users: set[str] = set()
        self.rt_keys = rt_keys
        self.rt_matched: set[int] = set()  # row positions in rt_keys


def _accumulate_batch(
    acc: _Accumulator, today: _DayState, df: pd.DataFrame, rt_users: set[str]
) -> None:
    failures = int(df["status"].eq("Fail").sum())
    today.events += len(df)
    today.failures += failures
    acc.events += len(df)
    acc.failures += failures
    for kind, group in df.groupby("source_account_type", observed=True):
        today.accounts_by_type.setdefault(str(kind), set()).update(group["source_user"].unique())
        acc.events_by_type[str(kind)] = acc.events_by_type.get(str(kind), 0) + len(group)
    for col in _UNKNOWN_COLUMNS:
        acc.unknown[col] += int(df[col].eq(UNKNOWN_VALUE).sum())
    acc.computers.update(df["source_computer"].unique(), df["destination_computer"].unique())
    today.redteam_users.update(df.loc[df["source_user"].isin(rt_users), "source_user"].unique())

    if not today.rt_keys.empty:
        matched = today.rt_keys.reset_index().merge(
            df[["timestamp", "source_user", "source_computer", "destination_computer"]]
            .drop_duplicates()
            .rename(columns={"source_user": "user"}),
            on=["timestamp", "user", "source_computer", "destination_computer"],
            how="inner",
        )
        today.rt_matched.update(int(i) for i in matched["index"])


def _close_day(acc: _Accumulator, today: _DayState, day: int) -> None:
    all_accounts: set[str] = set().union(*today.accounts_by_type.values())
    acc.per_day[day] = {
        "events": today.events,
        "failures": today.failures,
        "unique_source_accounts": len(all_accounts),
    }
    for kind, users in today.accounts_by_type.items():
        acc.accounts.setdefault(kind, set()).update(users)
        acc.user_days_by_type[kind] = acc.user_days_by_type.get(kind, 0) + len(users)
    acc.redteam_user_days.update((str(user), day) for user in today.redteam_users)
    acc.redteam_matched += len(today.rt_matched)


def _auth_section(acc: _Accumulator, days: list[int]) -> dict[str, Any]:
    return {
        "events": acc.events,
        "days": len(days),
        "failure_rate": acc.failures / acc.events if acc.events else 0.0,
        "unique_computers": len(acc.computers),
        "by_account_type": {
            kind: {
                "events": acc.events_by_type.get(kind, 0),
                "unique_source_accounts": len(acc.accounts.get(kind, set())),
                "source_account_days": acc.user_days_by_type.get(kind, 0),
            }
            for kind in POLICIES["all_accounts"]
        },
        "unknown_value_share": {
            col: (n / acc.events if acc.events else 0.0) for col, n in acc.unknown.items()
        },
        "per_day": {str(d): v for d, v in sorted(acc.per_day.items())},
    }


def _int_keys(counts: pd.Series) -> dict[str, int]:
    """``{day: count}`` with string keys (JSON) in ascending day order."""
    counts = counts.sort_index()
    days = counts.index.to_numpy(dtype="int64").tolist()
    return {str(d): int(n) for d, n in zip(days, counts.to_numpy().tolist(), strict=True)}


def _redteam_section(redteam: pd.DataFrame, days: list[int]) -> dict[str, Any]:
    per_user = redteam.groupby("user").agg(
        events=("timestamp", "size"),
        first_seconds=("timestamp", "min"),
        last_seconds=("timestamp", "max"),
        days_active=("day", "nunique"),
    )
    ingested = set(days)
    return {
        "events": len(redteam),
        "unique_users": int(redteam["user"].nunique()),
        "users_by_account_type": {
            str(k): int(v)
            for k, v in redteam.drop_duplicates("user")["account_type"].value_counts().items()
        },
        "first_event_seconds": int(redteam["timestamp"].min()),
        "last_event_seconds": int(redteam["timestamp"].max()),
        "first_event_day": float(redteam["timestamp"].min() / SECONDS_PER_DAY),
        "last_event_day": float(redteam["timestamp"].max() / SECONDS_PER_DAY),
        "unique_source_computers": int(redteam["source_computer"].nunique()),
        "unique_destination_computers": int(redteam["destination_computer"].nunique()),
        "unique_computers": len(
            set(redteam["source_computer"]) | set(redteam["destination_computer"])
        ),
        "events_per_day": _int_keys(redteam["day"].value_counts()),
        "users_per_day": _int_keys(redteam.groupby("day")["user"].nunique()),
        "events_outside_ingested_days": int((~redteam["day"].isin(ingested)).sum()),
        "user_days": int(redteam[["user", "day"]].drop_duplicates().shape[0]),
        "per_user_events": {
            "median": float(per_user["events"].median()),
            "max": int(per_user["events"].max()),
        },
        "per_user_days_active": {
            "median": float(per_user["days_active"].median()),
            "max": int(per_user["days_active"].max()),
        },
    }


def _policy_section(acc: _Accumulator, redteam: pd.DataFrame, rt_users: set[str]) -> dict[str, Any]:
    rt_user_days = set(zip(redteam["user"], redteam["day"].astype(int), strict=False))
    result: dict[str, Any] = {}
    for policy, kinds in POLICIES.items():
        accounts = set().union(*(acc.accounts.get(k, set()) for k in kinds))
        user_days = sum(acc.user_days_by_type.get(k, 0) for k in kinds)
        positive_users = rt_users & accounts
        positive_user_days = {
            ud for ud in acc.redteam_user_days if ud[0] in accounts
        } & rt_user_days
        result[policy] = {
            "account_types": list(kinds),
            "accounts": len(accounts),
            "account_days": user_days,
            "positive_accounts": len(positive_users),
            "positive_account_days": len(positive_user_days),
            "positive_rate_accounts": len(positive_users) / len(accounts) if accounts else 0.0,
            "positive_rate_account_days": (
                len(positive_user_days) / user_days if user_days else 0.0
            ),
            "redteam_users_not_observed": len(rt_users - accounts),
        }
    return result


def render_markdown(profile: dict[str, Any]) -> str:
    """Render the profile as a markdown report."""
    auth, rt, win = profile["auth"], profile["redteam"], profile["window"]
    lines = ["# SentinelGraph data profile", ""]
    lines += ["Generated by `sentinelgraph profile`. All numbers come from the ingested data.", ""]

    lines += ["## Auth events", "", "| Metric | Value |", "| --- | --- |"]
    lines += [
        f"| Events | {auth['events']:,} |",
        f"| Days | {auth['days']} |",
        f"| Failure rate | {auth['failure_rate']:.4%} |",
        f"| Unique computers | {auth['unique_computers']:,} |",
        "",
        "### By source account type",
        "",
        "| Type | Events | Unique accounts | Account-days |",
        "| --- | ---: | ---: | ---: |",
    ]
    for kind, v in auth["by_account_type"].items():
        lines.append(
            f"| {kind} | {v['events']:,} | {v['unique_source_accounts']:,} "
            f"| {v['source_account_days']:,} |"
        )
    lines += ["", "### Share of `?` (unknown) values", "", "| Column | Share |", "| --- | ---: |"]
    lines += [f"| {c} | {s:.4%} |" for c, s in auth["unknown_value_share"].items()]

    lines += ["", "## Red team", "", "| Metric | Value |", "| --- | --- |"]
    lines += [
        f"| Events | {rt['events']:,} |",
        f"| Unique users | {rt['unique_users']} |",
        f"| Users by account type | {rt['users_by_account_type']} |",
        f"| First event | {rt['first_event_seconds']:,} s (day {rt['first_event_day']:.2f}) |",
        f"| Last event | {rt['last_event_seconds']:,} s (day {rt['last_event_day']:.2f}) |",
        f"| Unique source / destination computers | {rt['unique_source_computers']} / "
        f"{rt['unique_destination_computers']} |",
        f"| User-days with red-team activity | {rt['user_days']} |",
        f"| Events found verbatim in auth | {rt['events_matched_exactly_in_auth']:,} "
        f"of {rt['events']:,} |",
        f"| Events outside ingested days | {rt['events_outside_ingested_days']:,} |",
        f"| Events per user (median / max) | {rt['per_user_events']['median']:g} / "
        f"{rt['per_user_events']['max']} |",
        f"| Active days per user (median / max) | {rt['per_user_days_active']['median']:g} / "
        f"{rt['per_user_days_active']['max']} |",
    ]

    lines += [
        "",
        "## Account-filtering policies and class balance",
        "",
        "| Policy | Accounts | Positive accounts | Account-days | Positive account-days "
        "| Positive rate (account-days) | Red-team users not observed |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for name, p in profile["policies"].items():
        lines.append(
            f"| {name} | {p['accounts']:,} | {p['positive_accounts']} | {p['account_days']:,} "
            f"| {p['positive_account_days']} | {p['positive_rate_account_days']:.5%} "
            f"| {p['redteam_users_not_observed']} |"
        )

    lines += ["", "## Time", "", "| Metric | Value |", "| --- | --- |"]
    lines += [f"| {k.replace('_', ' ')} | {v} |" for k, v in win.items()]
    lines += [
        "",
        "### Per day",
        "",
        "| Day | Auth events | Failures | Unique source accounts | Red-team events "
        "| Red-team users |",
        "| ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for day, v in auth["per_day"].items():
        lines.append(
            f"| {day} | {v['events']:,} | {v['failures']:,} | {v['unique_source_accounts']:,} "
            f"| {rt['events_per_day'].get(day, 0)} | {rt['users_per_day'].get(day, 0)} |"
        )
    return "\n".join(lines) + "\n"


def write_profile(parquet_dir: Path, output_dir: Path) -> tuple[Path, Path, dict[str, Any]]:
    """Build the profile and write ``data_profile.json`` and ``data_profile.md``."""
    profile = build_profile(parquet_dir)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    json_path = output_dir / "data_profile.json"
    md_path = output_dir / "data_profile.md"
    json_path.write_text(json.dumps(profile, indent=2) + "\n", encoding="utf-8", newline="\n")
    md_path.write_text(render_markdown(profile), encoding="utf-8", newline="\n")
    logger.info("profile_written", extra=fields(json=json_path, markdown=md_path))
    return json_path, md_path, profile
