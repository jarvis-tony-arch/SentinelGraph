"""Red-team label handling. EVALUATION ONLY.

Nothing in this package may be imported by feature, model or training code:
the detector is unsupervised, and labels exist only to measure it. A test
enforces this boundary.
"""

from pathlib import Path

import pandas as pd


def compromised_users(redteam: pd.DataFrame) -> set[str]:
    """Return the set of user accounts used by the red team."""
    return {str(user) for user in redteam["user"].unique()}


def load_redteam_parquet(parquet_dir: Path) -> pd.DataFrame:
    """Load ``redteam.parquet`` written by ``sentinelgraph ingest``."""
    path = Path(parquet_dir) / "redteam.parquet"
    if not path.is_file():
        raise FileNotFoundError(f"No ingested red-team data at {path}; run `sentinelgraph ingest`.")
    return pd.read_parquet(path)


def user_day_labels(redteam: pd.DataFrame) -> pd.DataFrame:
    """One row per red-team (user, day): event count and first event time.

    ``redteam`` is the output of :func:`load_redteam_parquet` (it has ``day``).
    A user-day is positive if it has at least one red-team event.
    """
    return (
        redteam.groupby(["user", "day"], as_index=False)
        .agg(redteam_events=("timestamp", "size"), first_redteam_ts=("timestamp", "min"))
        .sort_values(["day", "user"], ignore_index=True)
    )
