"""Read the day-partitioned Parquet produced by :mod:`sentinelgraph.ingest.chunked`.

Later phases should load data through these helpers so that they read only the
days and columns they need.
"""

from collections.abc import Iterable, Iterator, Sequence
from pathlib import Path

import pandas as pd
import pyarrow.dataset as ds

from sentinelgraph.ingest.chunked import AUTH_SUBDIR


def auth_dataset(parquet_dir: Path) -> ds.Dataset:
    """Open the auth Parquet as a dataset with an integer ``day`` partition."""
    path = Path(parquet_dir) / AUTH_SUBDIR
    if not path.is_dir():
        raise FileNotFoundError(f"No ingested auth data at {path}; run `sentinelgraph ingest`.")
    return ds.dataset(path, format="parquet", partitioning="hive")


def available_days(parquet_dir: Path) -> list[int]:
    """Days present in the ingested auth data, ascending."""
    path = Path(parquet_dir) / AUTH_SUBDIR
    if not path.is_dir():
        raise FileNotFoundError(f"No ingested auth data at {path}; run `sentinelgraph ingest`.")
    return sorted(int(p.name.split("=", 1)[1]) for p in path.glob("day=*") if p.is_dir())


def read_auth(
    parquet_dir: Path,
    days: Iterable[int] | None = None,
    columns: Sequence[str] | None = None,
) -> pd.DataFrame:
    """Load auth events, optionally restricted to some days and columns.

    The result includes a ``day`` column and is sorted by ``timestamp``.
    """
    dataset = auth_dataset(parquet_dir)
    selected = None if columns is None else list(dict.fromkeys([*columns, "day"]))
    flt = None if days is None else ds.field("day").isin(sorted(set(days)))
    df: pd.DataFrame = dataset.to_table(columns=selected, filter=flt).to_pandas()
    if "timestamp" in df.columns:
        df = df.sort_values("timestamp", kind="stable", ignore_index=True)
    return df


def iter_auth_days(
    parquet_dir: Path, columns: Sequence[str] | None = None
) -> Iterator[tuple[int, pd.DataFrame]]:
    """Yield ``(day, events)`` one day at a time, keeping memory bounded."""
    for day in available_days(parquet_dir):
        yield day, read_auth(parquet_dir, days=[day], columns=columns)


def iter_auth_batches(
    parquet_dir: Path,
    day: int,
    columns: Sequence[str] | None = None,
    batch_rows: int = 1_000_000,
    row_filter: ds.Expression | None = None,
) -> Iterator[pd.DataFrame]:
    """Yield one day's events in batches of at most ``batch_rows`` rows.

    Use this instead of :func:`read_auth` when a single day may not fit in
    memory (a LANL day can hold tens of millions of events). Batches are in
    file order, which is time order for LANL. ``row_filter`` is an optional
    extra pyarrow expression, e.g. ``ds.field("source_account_type") == "user"``.
    """
    dataset = auth_dataset(parquet_dir)
    selected = None if columns is None else list(columns)
    day_filter = ds.field("day") == day
    if row_filter is not None:
        day_filter = day_filter & row_filter
    for batch in dataset.to_batches(columns=selected, filter=day_filter, batch_size=batch_rows):
        if batch.num_rows:
            frame: pd.DataFrame = batch.to_pandas()
            yield frame
