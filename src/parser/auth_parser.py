"""Loading and validation of LANL authentication and red-team logs."""

from pathlib import Path

import pandas as pd

from src.config.settings import AUTH_COLUMNS, REDTEAM_COLUMNS
from src.utils.logging_utils import get_logger

logger = get_logger(__name__)


def validate_file(path: Path) -> bool:
    """Return ``True`` if ``path`` exists and is a regular file."""
    path = Path(path)
    if path.is_file():
        logger.info("Found input file: %s", path)
        return True
    logger.warning("Input file not found: %s", path)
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
        path: Path to a plain or compressed (``.gz``, ``.bz2``...) CSV file.
        nrows: Optionally read only the first ``nrows`` lines. The full LANL
            file has ~1 billion rows, so limiting this is strongly advised.
    """
    df = _read_csv(path, AUTH_COLUMNS, nrows)
    logger.info("Loaded %d authentication events from %s", len(df), path)
    return df


def load_redteam_events(path: Path) -> pd.DataFrame:
    """Load red-team ground-truth events (``time,user@domain,src,dst``)."""
    df = _read_csv(path, REDTEAM_COLUMNS, nrows=None)
    logger.info("Loaded %d red-team events from %s", len(df), path)
    return df


def is_machine_account(users: pd.Series) -> pd.Series:
    """Flag computer accounts (``C123$@DOM1``) and anonymous logons."""
    name = users.str.split("@").str[0]
    return name.str.endswith("$") | name.str.upper().eq("ANONYMOUS LOGON")
