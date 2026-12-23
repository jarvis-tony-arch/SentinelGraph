"""Chunked ingest: gzip CSV -> validated, day-partitioned Parquet.

Pipeline for each block of roughly ``block_size_mb`` of text:

1. The pyarrow CSV reader parses the block as text. Rows with the wrong number
   of fields are rejected here (reason ``field_count``).
2. pandera validates the values (see :mod:`sentinelgraph.ingest.schema`).
3. Valid rows get a typed ``timestamp``, a ``day`` and an account type for
   each side, then are appended to ``auth/day=<d>/part-0.parquet``.

Design choices:

* **Streaming, not loading.** Memory is bounded by the block size, not the
  file size, so the ~1 billion row LANL file fits on a laptop.
* **Day partitions (Hive style ``day=7``).** Later phases read only the days
  they need, and time-split evaluation maps directly onto folders.
* **Nothing is dropped silently.** Every rejected row is counted by reason,
  a sample is saved, and a JSON manifest records what happened.
* **Early stop.** LANL is sorted by time, so with ``end_day`` set the reader
  stops once a whole block lies past it. Out-of-order rows are counted, so
  the manifest shows whether that assumption held.
"""

import csv
import json
import shutil
import subprocess
import time
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import psutil
import pyarrow as pa
import pyarrow.csv as pacsv
import pyarrow.parquet as pq

from sentinelgraph import __version__
from sentinelgraph.config.settings import (
    AUTH_COLUMNS,
    REDTEAM_COLUMNS,
    AccountsConfig,
    IngestConfig,
)
from sentinelgraph.ingest.accounts import classify_accounts
from sentinelgraph.ingest.schema import AUTH_RAW_SCHEMA, REDTEAM_RAW_SCHEMA, validate_raw
from sentinelgraph.utils.logging_utils import fields, get_logger

logger = get_logger(__name__)

SECONDS_PER_DAY = 86_400
AUTH_SUBDIR = "auth"
REDTEAM_FILE = "redteam.parquet"
AUTH_MANIFEST = "manifest_auth.json"
REDTEAM_MANIFEST = "manifest_redteam.json"
AUTH_REJECTS = "rejects_auth.csv"
REDTEAM_REJECTS = "rejects_redteam.csv"

AUTH_ARROW_SCHEMA = pa.schema(
    [("timestamp", pa.int64())]
    + [(c, pa.string()) for c in AUTH_COLUMNS[1:]]
    + [("source_account_type", pa.string()), ("destination_account_type", pa.string())]
)


def _compression(cfg: IngestConfig) -> str | None:
    return None if cfg.compression == "none" else cfg.compression


def _git_commit() -> str | None:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            check=True,
            cwd=Path(__file__).parent,
        )
    except (OSError, subprocess.CalledProcessError):
        return None
    return out.stdout.strip() or None


def _prepare_output(path: Path, overwrite: bool) -> None:
    if path.exists():
        if not overwrite:
            raise FileExistsError(f"{path} already exists; pass overwrite=True to replace it.")
        if path.is_dir():
            shutil.rmtree(path)
        else:
            path.unlink()


@dataclass
class _RejectLog:
    """Counts rejected rows by reason and keeps the first few for inspection."""

    limit: int
    counts: dict[str, int] = field(default_factory=dict)
    samples: list[tuple[str, str]] = field(default_factory=list)

    def add(self, reason: str, text: str, count: int = 1) -> None:
        self.counts[reason] = self.counts.get(reason, 0) + count
        if len(self.samples) < self.limit:
            self.samples.append((reason, text))

    def add_frame(self, rejected: pd.DataFrame) -> None:
        columns = [c for c in rejected.columns if c != "reason"]
        for reason, group in rejected.groupby("reason", sort=False):
            self.counts[str(reason)] = self.counts.get(str(reason), 0) + len(group)
            room = self.limit - len(self.samples)
            sample = group[columns].head(max(room, 0)).fillna("").astype(str)
            for values in sample.to_numpy().tolist():
                self.samples.append((str(reason), ",".join(values)))

    @property
    def total(self) -> int:
        return sum(self.counts.values())

    def write(self, path: Path) -> None:
        with path.open("w", newline="", encoding="utf-8") as fh:
            writer = csv.writer(fh)
            writer.writerow(["reason", "raw_row"])
            writer.writerows(self.samples)


class _PeakMemory:
    """Track peak resident memory (works on Linux, macOS and Windows)."""

    def __init__(self) -> None:
        self._process = psutil.Process()
        self.peak = 0

    def sample(self) -> None:
        self.peak = max(self.peak, self._process.memory_info().rss)

    @property
    def peak_mb(self) -> float:
        return round(self.peak / 2**20, 1)


def _open_text_csv(
    source: Path, columns: list[str], block_size_mb: int, rejects: _RejectLog
) -> pacsv.CSVStreamingReader:
    """Stream a (compressed) CSV as text columns.

    Rows with too few *or* too many fields are counted as ``field_count`` and
    skipped. (pandas' reader would silently pad short rows with NaN.)
    """

    def on_invalid_row(row: Any) -> str:
        rejects.add("field_count", row.text)
        return "skip"

    return pacsv.open_csv(
        pa.input_stream(str(source), compression="detect"),
        read_options=pacsv.ReadOptions(column_names=columns, block_size=block_size_mb * 2**20),
        parse_options=pacsv.ParseOptions(invalid_row_handler=on_invalid_row),
        convert_options=pacsv.ConvertOptions(
            column_types={c: pa.string() for c in columns},
            strings_can_be_null=False,
            quoted_strings_can_be_null=False,
        ),
    )


def _with_derived_columns(
    df: pd.DataFrame, user_cols: tuple[str, str], accounts: AccountsConfig
) -> pd.DataFrame:
    out = df.copy()
    out["timestamp"] = out["timestamp"].astype("int64")
    for col, name in zip(
        user_cols, ("source_account_type", "destination_account_type"), strict=False
    ):
        out[name] = classify_accounts(
            out[col], accounts.user_pattern, accounts.system_accounts
        ).astype(str)
    return out


def ingest_auth(
    source: Path,
    output_dir: Path,
    ingest_cfg: IngestConfig | None = None,
    accounts: AccountsConfig | None = None,
    nrows: int | None = None,
    overwrite: bool = False,
) -> dict[str, Any]:
    """Convert a LANL ``auth`` file into day-partitioned Parquet.

    Args:
        source: ``auth.txt.gz`` (or any plain/compressed CSV in that format).
        output_dir: Folder that receives ``auth/``, the manifest and rejects.
        ingest_cfg: Block size, compression and optional day range.
        accounts: Account classification rules.
        nrows: Stop after this many parsed rows (for quick trials).
        overwrite: Replace an existing ``auth/`` folder.

    Returns:
        The manifest, also written to ``manifest_auth.json``.
    """
    cfg = ingest_cfg or IngestConfig()
    accounts = accounts or AccountsConfig()
    source, output_dir = Path(source), Path(output_dir)
    if not source.is_file():
        raise FileNotFoundError(f"Input file not found: {source}")
    target = output_dir / AUTH_SUBDIR
    _prepare_output(target, overwrite)
    target.mkdir(parents=True)

    started = datetime.now(UTC)
    clock = time.perf_counter()
    memory = _PeakMemory()
    rejects = _RejectLog(cfg.max_reject_samples)

    reader = _open_text_csv(source, AUTH_COLUMNS, cfg.block_size_mb, rejects)

    writers: dict[int, pq.ParquetWriter] = {}
    rows_per_day: dict[int, int] = {}
    rows_parsed = rows_written = rows_outside_window = out_of_order = 0
    last_max = -1
    stopped_early = False
    blocks = 0

    try:
        for batch in reader:
            blocks += 1
            if nrows is not None and rows_parsed + batch.num_rows > nrows:
                batch = batch.slice(0, nrows - rows_parsed)
            rows_parsed += batch.num_rows

            result = validate_raw(batch.to_pandas(), AUTH_RAW_SCHEMA)
            if not result.rejected.empty:
                rejects.add_frame(result.rejected)
            if result.valid.empty:
                continue
            df = _with_derived_columns(result.valid, ("source_user", "destination_user"), accounts)

            ts = df["timestamp"].to_numpy()
            running_max = np.maximum.accumulate(np.concatenate(([last_max], ts)))
            out_of_order += int((ts < running_max[:-1]).sum())
            last_max = int(running_max[-1])

            day = ts // SECONDS_PER_DAY
            keep = np.ones(len(df), dtype=bool)
            if cfg.start_day is not None:
                keep &= day >= cfg.start_day
            if cfg.end_day is not None:
                keep &= day <= cfg.end_day
            rows_outside_window += int((~keep).sum())
            df, day = df[keep], day[keep]

            for d in np.unique(day):
                part = df[day == d]
                table = pa.Table.from_pandas(part, schema=AUTH_ARROW_SCHEMA, preserve_index=False)
                d = int(d)
                if d not in writers:
                    folder = target / f"day={d}"
                    folder.mkdir()
                    writers[d] = pq.ParquetWriter(
                        folder / "part-0.parquet",
                        AUTH_ARROW_SCHEMA,
                        compression=_compression(cfg),
                    )
                writers[d].write_table(table)
                rows_per_day[d] = rows_per_day.get(d, 0) + len(part)
                rows_written += len(part)

            memory.sample()
            if blocks % 20 == 0:
                elapsed = time.perf_counter() - clock
                logger.info(
                    "ingest_progress",
                    extra=fields(
                        rows=rows_parsed,
                        rows_per_s=int(rows_parsed / elapsed),
                        last_day=int(last_max // SECONDS_PER_DAY),
                        peak_rss_mb=memory.peak_mb,
                    ),
                )

            past_end = cfg.end_day is not None and int(ts.min()) // SECONDS_PER_DAY > cfg.end_day
            if past_end or (nrows is not None and rows_parsed >= nrows):
                stopped_early = past_end
                break
    finally:
        for writer in writers.values():
            writer.close()

    if rejects.samples:
        rejects.write(output_dir / AUTH_REJECTS)
    runtime = time.perf_counter() - clock
    manifest = {
        "dataset": "auth",
        "source": str(source),
        "source_bytes": source.stat().st_size,
        "output": str(target),
        "rows_parsed_or_rejected": rows_parsed + rejects.counts.get("field_count", 0),
        "rows_written": rows_written,
        "rows_rejected": rejects.total,
        "rejected_by_reason": dict(sorted(rejects.counts.items())),
        "rows_outside_day_window": rows_outside_window,
        "out_of_order_rows": out_of_order,
        "stopped_early_at_end_day": stopped_early,
        "nrows_limit": nrows,
        "days": len(rows_per_day),
        "rows_per_day": {str(d): n for d, n in sorted(rows_per_day.items())},
        "runtime_seconds": round(runtime, 2),
        "rows_per_second": int(rows_parsed / runtime) if runtime else None,
        "peak_rss_mb": memory.peak_mb,
        "config": {"ingest": cfg.model_dump(), "accounts": accounts.model_dump()},
        "sentinelgraph_version": __version__,
        "git_commit": _git_commit(),
        "started_utc": started.isoformat(timespec="seconds"),
    }
    (output_dir / AUTH_MANIFEST).write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8", newline="\n"
    )
    logger.info(
        "auth_ingest_done",
        extra=fields(
            rows_written=rows_written,
            rows_rejected=rejects.total,
            days=len(rows_per_day),
            seconds=manifest["runtime_seconds"],
            peak_rss_mb=memory.peak_mb,
        ),
    )
    return manifest


def ingest_redteam(
    source: Path,
    output_dir: Path,
    accounts: AccountsConfig | None = None,
    overwrite: bool = False,
    max_reject_samples: int = 1000,
) -> dict[str, Any]:
    """Validate the red-team file and write ``redteam.parquet``.

    The file is small, so it is read in one go. It is stored in full (no day
    window) so the data profile can report all red-team activity.
    """
    accounts = accounts or AccountsConfig()
    source, output_dir = Path(source), Path(output_dir)
    if not source.is_file():
        raise FileNotFoundError(f"Input file not found: {source}")
    target = output_dir / REDTEAM_FILE
    _prepare_output(target, overwrite)
    output_dir.mkdir(parents=True, exist_ok=True)
    clock = time.perf_counter()

    rejects = _RejectLog(max_reject_samples)
    table = _open_text_csv(source, REDTEAM_COLUMNS, 16, rejects).read_all()
    if table.num_rows == 0 and rejects.counts.get("field_count", 0) > 0:
        raise ValueError(
            f"{source}: no row has the expected {len(REDTEAM_COLUMNS)} columns "
            f"({', '.join(REDTEAM_COLUMNS)})"
        )
    raw = table.to_pandas()
    result = validate_raw(raw, REDTEAM_RAW_SCHEMA)
    rejects.add_frame(result.rejected)

    df = result.valid.copy()
    df["timestamp"] = df["timestamp"].astype("int64")
    df["day"] = (df["timestamp"] // SECONDS_PER_DAY).astype("int64")
    df["account_type"] = classify_accounts(
        df["user"], accounts.user_pattern, accounts.system_accounts
    ).astype(str)
    df.to_parquet(target, index=False)
    if rejects.samples:
        rejects.write(output_dir / REDTEAM_REJECTS)

    manifest = {
        "dataset": "redteam",
        "source": str(source),
        "source_bytes": source.stat().st_size,
        "output": str(target),
        "rows_written": len(df),
        "rows_rejected": rejects.total,
        "rejected_by_reason": dict(sorted(rejects.counts.items())),
        "runtime_seconds": round(time.perf_counter() - clock, 2),
        "sentinelgraph_version": __version__,
        "git_commit": _git_commit(),
    }
    (output_dir / REDTEAM_MANIFEST).write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8", newline="\n"
    )
    logger.info(
        "redteam_ingest_done",
        extra=fields(rows_written=len(df), rows_rejected=rejects.total),
    )
    return manifest
