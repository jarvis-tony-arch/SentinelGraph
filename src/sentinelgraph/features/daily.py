"""Per user-day features, built by streaming the day-partitioned Parquet.

One row per (user, day). The unit of detection is the user-day: an analyst
reviews the accounts flagged for a day once that day's logs are in.

No look-ahead: a row for day ``d`` uses that day's events plus history from
days strictly before ``d``. Days are processed in time order and the history
is updated only after the day's row is computed, so a later day can never
influence an earlier row (a test checks this by rebuilding with fewer days).

The columns are the Phase 1 features computed per day (so the Phase 1
Isolation Forest can be evaluated per user-day) plus one novelty count:

* ``first_seen_destinations``: destination computers this user had never
  authenticated to on any earlier day [lateral movement reaches new hosts].
  On the first built day every destination is first-seen, because there is no
  history yet; the fit window absorbs this.
"""

import json
import time
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow.dataset as ds

from sentinelgraph import __version__
from sentinelgraph.config.settings import STATUS_FAIL, STATUS_SUCCESS
from sentinelgraph.ingest.accounts import POLICIES
from sentinelgraph.ingest.dataset import available_days, iter_auth_batches
from sentinelgraph.utils.logging_utils import fields, get_logger
from sentinelgraph.utils.run_info import PeakMemory, git_commit

logger = get_logger(__name__)

USER_DAY_FILE = "user_day.parquet"
_READ_COLUMNS = [
    "timestamp",
    "source_user",
    "destination_user",
    "source_computer",
    "destination_computer",
    "authentication_type",
    "logon_type",
    "status",
]
# (feature name, column whose distinct values per user-day it counts)
_DISTINCT = {
    "unique_source_computers": "source_computer",
    "unique_destination_computers": "destination_computer",
    "unique_authentication_types": "authentication_type",
    "unique_logon_types": "logon_type",
}
FEATURE_COLUMNS = [
    "total_events",
    "success_events",
    "failed_events",
    "failure_rate",
    *_DISTINCT,
    "cross_user_events",
    "active_time_span",
    "first_seen_destinations",
]


class _Encoder:
    """Map strings to stable integer codes, growing as new values appear."""

    def __init__(self) -> None:
        self._codes: dict[str, int] = {}

    def encode(self, values: pd.Series) -> np.ndarray:
        codes = self._codes
        for value in values.unique():
            if value not in codes:
                codes[value] = len(codes)
        return values.map(codes).to_numpy(dtype=np.int64)


@dataclass
class _History:
    """(user, destination) pairs seen on earlier days, as sorted int64 keys."""

    users: _Encoder = field(default_factory=_Encoder)
    hosts: _Encoder = field(default_factory=_Encoder)
    keys: np.ndarray = field(default_factory=lambda: np.empty(0, dtype=np.int64))

    def first_seen(self, pairs: pd.DataFrame) -> pd.Series:
        """Per user, how many of today's destinations are not in the history.

        Today's pairs are added to the history afterwards.
        """
        keys = (self.users.encode(pairs["source_user"]) << 32) | self.hosts.encode(
            pairs["destination_computer"]
        )
        new = ~np.isin(keys, self.keys, assume_unique=False)
        self.keys = np.union1d(self.keys, keys)
        counts: pd.Series = pairs.loc[new, "source_user"].value_counts()
        return counts


def _batch_partials(batch: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, pd.DataFrame]]:
    """Additive per-user sums and distinct (user, value) pairs for one batch."""
    events = batch.assign(
        is_success=batch["status"].eq(STATUS_SUCCESS),
        is_failed=batch["status"].eq(STATUS_FAIL),
        is_cross_user=batch["source_user"].ne(batch["destination_user"]),
    )
    sums = events.groupby("source_user", sort=False).agg(
        total_events=("status", "size"),
        success_events=("is_success", "sum"),
        failed_events=("is_failed", "sum"),
        cross_user_events=("is_cross_user", "sum"),
        first_ts=("timestamp", "min"),
        last_ts=("timestamp", "max"),
    )
    pairs = {col: batch[["source_user", col]].drop_duplicates() for col in set(_DISTINCT.values())}
    return sums, pairs


def _day_rows(
    day: int,
    sums: list[pd.DataFrame],
    pairs: dict[str, list[pd.DataFrame]],
    history: _History,
) -> pd.DataFrame:
    """Combine one day's batch partials into one row per user."""
    total = pd.concat(sums).groupby(level=0, sort=True)
    rows = total.agg(
        {
            "total_events": "sum",
            "success_events": "sum",
            "failed_events": "sum",
            "cross_user_events": "sum",
            "first_ts": "min",
            "last_ts": "max",
        }
    )
    distinct = {col: pd.concat(parts).drop_duplicates() for col, parts in pairs.items()}
    for feature, col in _DISTINCT.items():
        rows[feature] = distinct[col].groupby("source_user").size()
    rows["first_seen_destinations"] = history.first_seen(distinct["destination_computer"])
    rows = rows.fillna({"first_seen_destinations": 0})
    rows["failure_rate"] = rows["failed_events"] / rows["total_events"] * 100
    rows["active_time_span"] = rows["last_ts"] - rows["first_ts"]
    rows = rows.drop(columns=["first_ts", "last_ts"]).rename_axis("user").reset_index()
    rows.insert(0, "day", day)
    int_cols = [c for c in FEATURE_COLUMNS if c != "failure_rate"]
    rows[int_cols] = rows[int_cols].astype("int64")
    return rows[["day", "user", *FEATURE_COLUMNS]]


def build_user_day_features(
    parquet_dir: Path,
    first_day: int,
    last_day: int,
    population: str = "users_only",
    batch_rows: int = 1_000_000,
    memory: PeakMemory | None = None,
) -> pd.DataFrame:
    """Build features for every user-day in ``[first_day, last_day]``.

    Only source accounts whose type is kept by ``population`` (see
    :data:`sentinelgraph.ingest.accounts.POLICIES`) are scored. History for
    first-seen features starts at ``first_day``.
    """
    if population not in POLICIES:
        raise ValueError(f"Unknown population {population!r}; choose from {sorted(POLICIES)}")
    days = [d for d in available_days(parquet_dir) if first_day <= d <= last_day]
    if not days:
        raise ValueError(f"No ingested days between {first_day} and {last_day}")
    row_filter = ds.field("source_account_type").isin(list(POLICIES[population]))
    history = _History()
    frames = []
    for day in days:
        sums: list[pd.DataFrame] = []
        pairs: dict[str, list[pd.DataFrame]] = {col: [] for col in set(_DISTINCT.values())}
        events = 0
        for batch in iter_auth_batches(parquet_dir, day, _READ_COLUMNS, batch_rows, row_filter):
            batch_sums, batch_pairs = _batch_partials(batch)
            sums.append(batch_sums)
            for col, part in batch_pairs.items():
                pairs[col].append(part)
            events += len(batch)
            if memory is not None:
                memory.sample()
        if not sums:
            logger.warning("feature_day_empty", extra=fields(day=day))
            continue
        frames.append(_day_rows(day, sums, pairs, history))
        logger.info(
            "feature_day_done",
            extra=fields(day=day, events=events, user_days=len(frames[-1])),
        )
    return pd.concat(frames, ignore_index=True)


def write_user_day_features(
    parquet_dir: Path,
    output_dir: Path,
    first_day: int,
    last_day: int,
    population: str = "users_only",
) -> tuple[Path, dict[str, Any]]:
    """Build the user-day features and write them with a JSON manifest."""
    started = time.perf_counter()
    memory = PeakMemory()
    features = build_user_day_features(parquet_dir, first_day, last_day, population, memory=memory)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / USER_DAY_FILE
    features.to_parquet(path, index=False)
    manifest: dict[str, Any] = {
        "parquet_dir": str(parquet_dir),
        "first_day": first_day,
        "last_day": last_day,
        "population": population,
        "days": sorted(int(d) for d in features["day"].unique()),
        "user_days": len(features),
        "users": int(features["user"].nunique()),
        "columns": list(features.columns),
        "runtime_seconds": round(time.perf_counter() - started, 2),
        "peak_rss_mb": memory.peak_mb,
        "sentinelgraph_version": __version__,
        "git_commit": git_commit(),
    }
    (output_dir / "manifest_features.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8", newline="\n"
    )
    logger.info("features_written", extra=fields(path=path, user_days=len(features)))
    return path, manifest


def load_user_day_features(path: Path, columns: Sequence[str] | None = None) -> pd.DataFrame:
    """Load a table written by :func:`write_user_day_features`."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"No feature table at {path}; run `sentinelgraph build-features`.")
    return pd.read_parquet(path, columns=list(columns) if columns else None)
