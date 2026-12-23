import json

import pytest

from sentinelgraph.config.settings import SYNTHETIC_AUTH_FILE, SYNTHETIC_REDTEAM_FILE
from sentinelgraph.evaluation.data_profile import build_profile, render_markdown, write_profile
from sentinelgraph.ingest.accounts import classify_accounts
from sentinelgraph.ingest.chunked import ingest_auth, ingest_redteam
from sentinelgraph.ingest.readers import load_auth_events, load_redteam_events
from sentinelgraph.labels.redteam import load_redteam_parquet


@pytest.fixture(scope="module")
def ingested(tmp_path_factory):
    out = tmp_path_factory.mktemp("parquet")
    ingest_auth(SYNTHETIC_AUTH_FILE, out)
    ingest_redteam(SYNTHETIC_REDTEAM_FILE, out)
    return out


@pytest.fixture(scope="module")
def profile(ingested):
    return build_profile(ingested)


@pytest.fixture(scope="module")
def raw():
    """Independent ground truth computed with plain pandas."""
    auth = load_auth_events(SYNTHETIC_AUTH_FILE)
    auth["kind"] = classify_accounts(auth["source_user"]).astype(str)
    auth["day"] = auth["timestamp"] // 86400
    return auth, load_redteam_events(SYNTHETIC_REDTEAM_FILE)


def test_auth_totals(profile, raw):
    auth, _ = raw
    assert profile["auth"]["events"] == len(auth)
    assert profile["auth"]["days"] == 3
    assert profile["auth"]["failure_rate"] == pytest.approx((auth["status"] == "Fail").mean())
    by_type = profile["auth"]["by_account_type"]
    for kind, group in auth.groupby("kind"):
        assert by_type[kind]["events"] == len(group)
        assert by_type[kind]["unique_source_accounts"] == group["source_user"].nunique()
        assert by_type[kind]["source_account_days"] == len(
            group[["source_user", "day"]].drop_duplicates()
        )
    assert profile["auth"]["unknown_value_share"]["authentication_type"] == pytest.approx(
        (auth["authentication_type"] == "?").mean()
    )


def test_redteam_section(profile, raw):
    _, rt = raw
    section = profile["redteam"]
    assert section["events"] == len(rt)
    assert section["unique_users"] == rt["user"].nunique() == 7
    assert section["first_event_seconds"] == rt["timestamp"].min()
    assert sum(section["events_per_day"].values()) == len(rt)
    # One planted red-team user never appears in the auth log.
    assert section["events_matched_exactly_in_auth"] == len(rt) - 1
    assert section["events_outside_ingested_days"] == 0


def test_policies(profile, raw):
    auth, rt = raw
    policies = profile["policies"]
    users_only = policies["users_only"]
    assert users_only["accounts"] == auth.loc[auth["kind"] == "user", "source_user"].nunique()
    assert users_only["positive_accounts"] == 6  # 5 early attackers + the late one (U180)
    assert users_only["redteam_users_not_observed"] == 1
    observed = rt.assign(day=rt["timestamp"] // 86400).merge(
        auth[["source_user", "day"]].drop_duplicates(),
        left_on=["user", "day"],
        right_on=["source_user", "day"],
    )
    assert users_only["positive_account_days"] == len(observed[["user", "day"]].drop_duplicates())
    # Wider policies keep more accounts but the same positives (all are users).
    assert (
        policies["all_accounts"]["accounts"]
        > policies["exclude_machine_anonymous"]["accounts"]
        > users_only["accounts"]
    )
    assert {p["positive_accounts"] for p in policies.values()} == {6}


def test_batch_size_does_not_change_profile(ingested, profile):
    assert build_profile(ingested, batch_rows=997) == profile


def test_window(profile):
    assert profile["window"]["first_auth_day"] == 0
    assert profile["window"]["last_redteam_day"] == 2
    assert profile["window"]["days_of_history_before_first_redteam_day"] == 0


def test_write_and_render(ingested, tmp_path, profile):
    json_path, md_path, _ = write_profile(ingested, tmp_path / "report")
    assert json.loads(json_path.read_text())["auth"]["events"] == profile["auth"]["events"]
    text = md_path.read_text()
    for heading in ("## Auth events", "## Red team", "## Account-filtering policies"):
        assert heading in text
    assert render_markdown(profile) == text


def test_redteam_parquet_missing(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_redteam_parquet(tmp_path)
