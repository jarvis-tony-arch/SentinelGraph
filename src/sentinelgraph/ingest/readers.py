"""Readers for LANL authentication and red-team logs.

Phase 1 scope: whole-file (optionally truncated) reads into pandas. Chunked
streaming to Parquet for the full billion-row file arrives in Phase 2.
"""

from pathlib import Path

import pandas as pd

from sentinelgraph.config.settings import AUTH_COLUMNS, REDTEAM_COLUMNS
from sentinelgraph.ingest.accounts import classify_accounts
from sentinelgraph.utils.logging_utils import fields, get_logger

logger = get_logger(__name__)


def validate_file(path: Path) -> bool:
    """Return ``True`` if ``path`` exists and is a regular file."""
    path = Path(path)
    if path.is_file():
        logger.info("input_file_found", extra=fields(path=path))
        return True
    logger.warning("input_file_missing", extra=fields(path=path))
    return False


def _read_csv(path: Path, columns: list[str], nrows: int | None) -> pd.DataFrame:
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Input file not found: {path}")
    try:
        df = pd.read_csv(
            path,
            header=None,
            names=columns,
            nrows=nrows,
            compression="infer",
            # Read everything as text: LANL uses "?" for unknown values, and we
            # want to keep those as an explicit category rather than NaN.
            dtype=str,
            keep_default_na=False,
        )
    except pd.errors.EmptyDataError as exc:
        raise ValueError(f"Input file is empty: {path}") from exc
    if df.empty:
        raise ValueError(f"Input file is empty: {path}")
    df["timestamp"] = pd.to_numeric(df["timestamp"], errors="raise").astype("int64")
    return df


def load_auth_events(path: Path, nrows: int | None = None) -> pd.DataFrame:
    """Load authentication events in the LANL ``auth.txt`` format.

    Each line is ``time,src_user@domain,dst_user@domain,src_computer,
    dst_computer,auth_type,logon_type,orientation,Success|Fail``.

    Args:
        path: Plain or compressed (``.gz``, ``.bz2``...) CSV file.
        nrows: Read only the first ``nrows`` lines. The full LANL file has
            roughly a billion rows, so limit this until Phase 2's chunked ingest.
    """
    df = _read_csv(path, AUTH_COLUMNS, nrows)
    logger.info("auth_events_loaded", extra=fields(rows=len(df), path=path))
    return df


def load_redteam_events(path: Path) -> pd.DataFrame:
    """Load red-team ground-truth events (``time,user@domain,src,dst``)."""
    df = _read_csv(path, REDTEAM_COLUMNS, nrows=None)
    logger.info("redteam_events_loaded", extra=fields(rows=len(df), path=path))
    return df


def is_machine_account(users: pd.Series) -> pd.Series:
    """Flag non-human accounts: computer (``C123$``), anonymous and service accounts.

    Security rationale: these accounts authenticate automatically and in huge
    volumes, so they drown out human behaviour; the red-team labels are human
    user accounts. Classification rules live in :mod:`sentinelgraph.ingest.accounts`.
    """
    kinds = classify_accounts(users)
    return pd.Series(kinds.isin(["machine", "anonymous", "system"]), index=users.index)
