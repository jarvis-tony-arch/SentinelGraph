"""Summarise candidate time splits: auth volume and red-team positives per split.

Used to choose the fit / validate / test windows. It reads labels, so it lives
under ``evaluation`` and detection code must never import it. It only counts;
it never tunes anything.
"""

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pyarrow.dataset as ds

from sentinelgraph.ingest.dataset import auth_dataset
from sentinelgraph.labels.redteam import load_redteam_parquet

# Proposed in docs/DESIGN.md (Phase 2); Phase 3 fixes the final splits.
PROPOSED_SPLITS = ("fit:0-7", "validate:8-14", "test:15-29")

_SPLIT_RE = re.compile(r"^(?P<name>[A-Za-z_][\w-]*):(?P<first>\d+)-(?P<last>\d+)$")


@dataclass(frozen=True)
class Split:
    """A named, inclusive range of days."""

    name: str
    first_day: int
    last_day: int


def parse_splits(specs: list[str] | tuple[str, ...]) -> list[Split]:
    """Parse ``name:first-last`` specs. Splits must be in time order and must not overlap."""
    if not specs:
        raise ValueError("Give at least one split, e.g. fit:0-7")
    splits: list[Split] = []
    for spec in specs:
        match = _SPLIT_RE.match(spec.strip())
        if match is None:
            raise ValueError(f"Bad split {spec!r}: expected name:first-last, e.g. fit:0-7")
        split = Split(match["name"], int(match["first"]), int(match["last"]))
        if split.last_day < split.first_day:
            raise ValueError(f"Bad split {spec!r}: last day is before first day")
        if splits and split.first_day <= splits[-1].last_day:
            raise ValueError(
                f"Split {split.name!r} starts on day {split.first_day}, not after "
                f"{splits[-1].name!r} ends (day {splits[-1].last_day})"
            )
        if split.name in {s.name for s in splits}:
            raise ValueError(f"Split name {split.name!r} is used twice")
        splits.append(split)
    return splits


def summarize_splits(parquet_dir: Path, splits: list[Split]) -> list[dict[str, Any]]:
    """Count auth events and red-team positives in each split.

    ``redteam_users_new`` counts users not positive in any earlier split: a user
    caught in validation who reappears in test makes the test easier.
    """
    dataset = auth_dataset(parquet_dir)
    redteam = load_redteam_parquet(parquet_dir)
    seen: set[str] = set()
    rows: list[dict[str, Any]] = []
    for split in splits:
        in_split = (ds.field("day") >= split.first_day) & (ds.field("day") <= split.last_day)
        rt = redteam[(redteam["day"] >= split.first_day) & (redteam["day"] <= split.last_day)]
        users = set(rt["user"])
        rows.append(
            {
                "split": split.name,
                "first_day": split.first_day,
                "last_day": split.last_day,
                "auth_events": int(dataset.count_rows(filter=in_split)),
                "redteam_events": len(rt),
                "redteam_users": len(users),
                "redteam_user_days": int(rt.groupby(["user", "day"]).ngroups),
                "redteam_users_new": len(users - seen),
            }
        )
        seen |= users
    return rows


def render_markdown(rows: list[dict[str, Any]]) -> str:
    """Render the split summary as a Markdown table."""
    lines = [
        "| Split | Days | Auth events | Red-team events | Red-team users "
        "| Red-team user-days | Users new to this split |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for r in rows:
        lines.append(
            f"| {r['split']} | {r['first_day']}-{r['last_day']} | {r['auth_events']:,} "
            f"| {r['redteam_events']} | {r['redteam_users']} | {r['redteam_user_days']} "
            f"| {r['redteam_users_new']} |"
        )
    return "\n".join(lines) + "\n"
