import gzip

import pytest

from sentinelgraph.config.settings import AUTH_COLUMNS, REDTEAM_COLUMNS
from sentinelgraph.ingest.readers import (
    is_machine_account,
    load_auth_events,
    load_redteam_events,
    validate_file,
)

AUTH_LINES = (
    "1,U1@DOM1,U1@DOM1,C1,C2,Kerberos,Network,LogOn,Success\n"
    "2,C3$@DOM1,C3$@DOM1,C3,C3,?,?,TGS,Fail\n"
    "3,ANONYMOUS LOGON@C586,ANONYMOUS LOGON@C586,C4,C586,NTLM,Network,LogOn,Success\n"
)


@pytest.fixture
def auth_gz(tmp_path):
    path = tmp_path / "auth.txt.gz"
    with gzip.open(path, "wt") as fh:
        fh.write(AUTH_LINES)
    return path


def test_load_auth_events_parses_schema(auth_gz):
    df = load_auth_events(auth_gz)
    assert list(df.columns) == AUTH_COLUMNS
    assert len(df) == 3
    assert df["timestamp"].dtype == "int64"
    # "?" placeholders in LANL data must be kept as strings, not NaN
    assert df.loc[1, "authentication_type"] == "?"


def test_load_auth_events_respects_nrows(auth_gz):
    assert len(load_auth_events(auth_gz, nrows=2)) == 2


def test_load_auth_events_plain_text(tmp_path):
    path = tmp_path / "auth.txt"
    path.write_text(AUTH_LINES)
    assert len(load_auth_events(path)) == 3


def test_missing_file_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_auth_events(tmp_path / "nope.txt.gz")
    assert validate_file(tmp_path / "nope.txt.gz") is False


def test_empty_file_raises(tmp_path):
    path = tmp_path / "empty.txt"
    path.write_text("")
    with pytest.raises(ValueError, match="empty"):
        load_auth_events(path)


def test_load_redteam_events(tmp_path):
    path = tmp_path / "redteam.txt"
    path.write_text("150885,U620@DOM1,C17693,C1003\n151036,U748@DOM1,C17693,C305\n")
    df = load_redteam_events(path)
    assert list(df.columns) == REDTEAM_COLUMNS
    assert set(df["user"]) == {"U620@DOM1", "U748@DOM1"}


def test_is_machine_account(auth_gz):
    df = load_auth_events(auth_gz)
    assert is_machine_account(df["source_user"]).tolist() == [False, True, True]
