import csv
import json
from pathlib import Path

import pandas as pd
import pytest
from pandera.errors import SchemaErrors

from sentinelgraph.config.settings import (
    SYNTHETIC_AUTH_FILE,
    SYNTHETIC_REDTEAM_FILE,
    AccountsConfig,
    IngestConfig,
)
from sentinelgraph.ingest.accounts import classify_accounts
from sentinelgraph.ingest.chunked import ingest_auth, ingest_redteam
from sentinelgraph.ingest.dataset import (
    auth_dataset,
    available_days,
    iter_auth_days,
    read_auth,
)
from sentinelgraph.ingest.readers import load_auth_events
from sentinelgraph.ingest.schema import AUTH_RAW_SCHEMA, validate_raw

FIXTURES = Path(__file__).parent / "fixtures"
MALFORMED_AUTH = FIXTURES / "auth_malformed.txt"
MALFORMED_REDTEAM = FIXTURES / "redteam_malformed.txt"


# --------------------------------------------------------------------------- #
# Account classification
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize(
    ("account", "expected"),
    [
        ("U123@DOM1", "user"),
        ("C625$@DOM1", "machine"),
        ("ANONYMOUS LOGON@C586", "anonymous"),
        ("SYSTEM@C9", "system"),
        ("local service@C3", "system"),
        ("NETWORK SERVICE@C3", "system"),
        ("svc_backup@DOM1", "other"),
        ("U12x@DOM1", "other"),
        ("", "other"),
    ],
)
def test_classify_accounts(account, expected):
    assert classify_accounts(pd.Series([account])).tolist() == [expected]


def test_classify_accounts_custom_pattern_and_order():
    accounts = pd.Series(["svc_backup@DOM1", "U1@DOM1", "U1@DOM1"], index=[7, 8, 9])
    result = classify_accounts(accounts, user_pattern=r"^svc_\w+$", system_accounts=[])
    assert result.tolist() == ["user", "other", "other"]
    assert result.index.tolist() == [7, 8, 9]


# --------------------------------------------------------------------------- #
# Row validation
# --------------------------------------------------------------------------- #
def _raw(rows):
    return pd.DataFrame(rows, columns=list(AUTH_RAW_SCHEMA.columns))


def test_validate_raw_all_valid():
    df = _raw([["1", "U1@D", "U1@D", "C1", "C2", "?", "?", "LogOn", "Success"]])
    result = validate_raw(df, AUTH_RAW_SCHEMA)
    assert len(result.valid) == 1
    assert result.reasons == {}
    assert result.rejected.empty


def test_validate_raw_counts_each_row_once_by_first_bad_column():
    df = _raw(
        [
            ["1", "U1@D", "U1@D", "C1", "C2", "K", "N", "LogOn", "Success"],
            ["x", "U1@D", "U1@D", "C1", "C2", "K", "N", "LogOn", "Bad"],  # two problems
            ["2", "", "U1@D", "C1", "C2", "K", "N", "LogOn", "Success"],
            ["3", "U1@D", "U1@D", "C1", "C2", "K", "N", "LogOn", "fail"],
        ]
    )
    result = validate_raw(df, AUTH_RAW_SCHEMA)
    assert len(result.valid) == 1
    assert result.reasons == {"timestamp": 1, "source_user": 1, "status": 1}
    assert set(result.rejected["reason"]) == {"timestamp", "source_user", "status"}


def test_validate_raw_schema_error_is_raised():
    with pytest.raises(SchemaErrors):
        validate_raw(pd.DataFrame({"timestamp": ["1"]}), AUTH_RAW_SCHEMA)


# --------------------------------------------------------------------------- #
# Auth ingest
# --------------------------------------------------------------------------- #
def test_ingest_malformed_file_counts_every_reject(tmp_path):
    m = ingest_auth(MALFORMED_AUTH, tmp_path)
    assert m["rows_parsed_or_rejected"] == 12
    assert m["rows_written"] == 7
    assert m["rejected_by_reason"] == {
        "field_count": 2,
        "source_user": 1,
        "status": 1,
        "timestamp": 1,
    }
    assert m["rows_rejected"] == 5
    assert m["out_of_order_rows"] == 1  # 86399 after 86400
    assert m["rows_per_day"] == {"0": 5, "1": 1, "2": 1}
    assert available_days(tmp_path) == [0, 1, 2]

    with (tmp_path / "rejects_auth.csv").open() as fh:
        rows = list(csv.DictReader(fh))
    assert len(rows) == 5
    assert {r["reason"] for r in rows} == {"field_count", "source_user", "status", "timestamp"}
    assert any(r["raw_row"].startswith("abc,") for r in rows)

    saved = json.loads((tmp_path / "manifest_auth.json").read_text())
    assert saved["rows_written"] == 7
    assert saved["peak_rss_mb"] > 0


def test_ingested_types_and_derived_columns(tmp_path):
    ingest_auth(MALFORMED_AUTH, tmp_path)
    df = read_auth(tmp_path)
    assert df["timestamp"].dtype == "int64"
    assert df["timestamp"].is_monotonic_increasing  # read_auth sorts
    assert set(df["day"]) == {0, 1, 2}
    types = dict(zip(df["source_user"], df["source_account_type"], strict=False))
    assert types["U1@DOM1"] == "user"
    assert types["C7$@DOM1"] == "machine"
    assert types["SYSTEM@C9"] == "system"
    assert types["ANONYMOUS LOGON@C586"] == "anonymous"
    assert (df["authentication_type"] == "?").sum() == 1  # unknowns kept, not NaN
    cross = df[df["source_user"] != df["destination_user"]]
    assert cross["destination_account_type"].tolist() == ["user"]


def test_synthetic_roundtrip_matches_plain_reader(tmp_path):
    m = ingest_auth(SYNTHETIC_AUTH_FILE, tmp_path)
    original = load_auth_events(SYNTHETIC_AUTH_FILE)
    assert m["rows_written"] == len(original)
    assert m["rows_rejected"] == 0
    assert sum(m["rows_per_day"].values()) == len(original)

    stored = read_auth(tmp_path)
    cols = list(original.columns)
    key = ["timestamp", "source_user", "destination_computer", "status"]
    a = original.sort_values(key, ignore_index=True)
    b = stored[cols].sort_values(key, ignore_index=True)
    pd.testing.assert_frame_equal(a, b, check_dtype=False)


def test_block_size_does_not_change_output(tmp_path):
    big = ingest_auth(SYNTHETIC_AUTH_FILE, tmp_path / "big", IngestConfig(block_size_mb=64))
    small = ingest_auth(SYNTHETIC_AUTH_FILE, tmp_path / "small", IngestConfig(block_size_mb=1))
    assert big["rows_per_day"] == small["rows_per_day"]
    assert len(read_auth(tmp_path / "small")) == len(read_auth(tmp_path / "big"))


def test_day_window_and_early_stop(tmp_path):
    m = ingest_auth(SYNTHETIC_AUTH_FILE, tmp_path, IngestConfig(start_day=1, end_day=1))
    assert available_days(tmp_path) == [1]
    assert m["rows_outside_day_window"] > 0
    assert list(m["rows_per_day"]) == ["1"]


def test_early_stop_with_small_blocks(tmp_path):
    cfg = IngestConfig(end_day=0, block_size_mb=1)
    m = ingest_auth(SYNTHETIC_AUTH_FILE, tmp_path, cfg)
    assert m["stopped_early_at_end_day"] is True
    assert available_days(tmp_path) == [0]


def test_nrows_limit(tmp_path):
    m = ingest_auth(SYNTHETIC_AUTH_FILE, tmp_path, IngestConfig(block_size_mb=1), nrows=1000)
    assert m["rows_written"] == 1000
    assert m["nrows_limit"] == 1000


def test_existing_output_needs_overwrite(tmp_path):
    ingest_auth(MALFORMED_AUTH, tmp_path)
    with pytest.raises(FileExistsError):
        ingest_auth(MALFORMED_AUTH, tmp_path)
    assert ingest_auth(MALFORMED_AUTH, tmp_path, overwrite=True)["rows_written"] == 7


def test_missing_source(tmp_path):
    with pytest.raises(FileNotFoundError):
        ingest_auth(tmp_path / "missing.gz", tmp_path / "out")
    with pytest.raises(FileNotFoundError):
        ingest_redteam(tmp_path / "missing.gz", tmp_path / "out")


def test_compression_none_and_custom_accounts(tmp_path):
    accounts = AccountsConfig(user_pattern=r"^SYSTEM$", system_accounts=[])
    ingest_auth(MALFORMED_AUTH, tmp_path, IngestConfig(compression="none"), accounts)
    df = read_auth(tmp_path)
    assert set(df.loc[df["source_account_type"] == "user", "source_user"]) == {"SYSTEM@C9"}


def test_invalid_day_window_config():
    with pytest.raises(ValueError):
        IngestConfig(start_day=5, end_day=2)


# --------------------------------------------------------------------------- #
# Red-team ingest
# --------------------------------------------------------------------------- #
def test_ingest_redteam_synthetic(tmp_path):
    m = ingest_redteam(SYNTHETIC_REDTEAM_FILE, tmp_path)
    df = pd.read_parquet(tmp_path / "redteam.parquet")
    assert m["rows_written"] == len(df) == 231
    assert (df["day"] == df["timestamp"] // 86400).all()
    assert set(df["account_type"]) == {"user"}


def test_ingest_redteam_malformed(tmp_path):
    m = ingest_redteam(MALFORMED_REDTEAM, tmp_path)
    assert m["rows_written"] == 1
    assert m["rejected_by_reason"] == {"field_count": 1, "timestamp": 1}
    assert (tmp_path / "rejects_redteam.csv").is_file()
    with pytest.raises(FileExistsError):
        ingest_redteam(MALFORMED_REDTEAM, tmp_path)


def test_ingest_redteam_wrong_column_count(tmp_path):
    bad = tmp_path / "rt.txt"
    bad.write_text("1,U1@DOM1,C1\n2,U2@DOM1,C2\n")
    with pytest.raises(ValueError, match="expected 4 columns"):
        ingest_redteam(bad, tmp_path / "out")


# --------------------------------------------------------------------------- #
# Dataset helpers
# --------------------------------------------------------------------------- #
def test_dataset_helpers(tmp_path):
    ingest_auth(SYNTHETIC_AUTH_FILE, tmp_path)
    assert auth_dataset(tmp_path).count_rows() == 27129
    subset = read_auth(tmp_path, days=[2], columns=["source_user"])
    assert list(subset.columns) == ["source_user", "day"]
    assert set(subset["day"]) == {2}
    seen = [(day, len(df)) for day, df in iter_auth_days(tmp_path, columns=["timestamp"])]
    assert [d for d, _ in seen] == [0, 1, 2]
    assert sum(n for _, n in seen) == 27129


def test_dataset_helpers_missing(tmp_path):
    with pytest.raises(FileNotFoundError):
        available_days(tmp_path)
    with pytest.raises(FileNotFoundError):
        auth_dataset(tmp_path)
