"""Daily authentication edges: the raw material for every graph.

One row per (day, user, source host, destination host), with the number of
events, failures, and the first and last time it was used that day. This is
both graphs at once:

* user -> host (bipartite): ``(user, dst)``. A user "reaches" a host.
* host -> host: ``(src, dst)`` with ``src != dst``. A logon from one machine to
  another, which is how lateral movement shows up. Local logons
  (``src == dst``, over half of LANL's events) are not movement and stay out of
  the host graph.

Grouping is done by pyarrow, one day at a time, so memory stays bounded by a
single day's events.
"""

from pathlib import Path

import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.dataset as ds

from sentinelgraph.config.settings import STATUS_FAIL
from sentinelgraph.ingest.accounts import POLICIES
from sentinelgraph.ingest.dataset import auth_dataset

EDGE_COLUMNS = ["day", "user", "src", "dst", "events", "failed", "first_ts", "last_ts"]


def daily_edges(parquet_dir: Path, day: int, population: str = "users_only") -> pd.DataFrame:
    """Aggregate one day's events to (user, src, dst) edges, sorted."""
    if population not in POLICIES:
        raise ValueError(f"Unknown population {population!r}; choose from {sorted(POLICIES)}")
    keep = ds.field("source_account_type").isin(list(POLICIES[population])) & (
        ds.field("day") == day
    )
    table = auth_dataset(parquet_dir).to_table(
        columns=["timestamp", "source_user", "source_computer", "destination_computer", "status"],
        filter=keep,
    )
    failed = pc.cast(pc.equal(table["status"], STATUS_FAIL), pa.int64())
    table = table.append_column("failed", failed)
    grouped = table.group_by(["source_user", "source_computer", "destination_computer"]).aggregate(
        [
            ("timestamp", "count"),
            ("failed", "sum"),
            ("timestamp", "min"),
            ("timestamp", "max"),
        ]
    )
    frame = grouped.to_pandas().rename(
        columns={
            "source_user": "user",
            "source_computer": "src",
            "destination_computer": "dst",
            "timestamp_count": "events",
            "failed_sum": "failed",
            "timestamp_min": "first_ts",
            "timestamp_max": "last_ts",
        }
    )
    frame.insert(0, "day", day)
    for col in ["user", "src", "dst"]:
        frame[col] = frame[col].astype(str)
    for col in ["events", "failed", "first_ts", "last_ts"]:
        frame[col] = frame[col].astype("int64")
    result: pd.DataFrame = frame[EDGE_COLUMNS].sort_values(
        ["user", "src", "dst"], ignore_index=True
    )
    return result
