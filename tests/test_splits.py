import pytest
from typer.testing import CliRunner

from sentinelgraph.cli import app
from sentinelgraph.config.settings import SYNTHETIC_AUTH_FILE, SYNTHETIC_REDTEAM_FILE
from sentinelgraph.evaluation.splits import Split, parse_splits, render_markdown, summarize_splits
from sentinelgraph.ingest.chunked import ingest_auth, ingest_redteam
from sentinelgraph.ingest.readers import load_auth_events, load_redteam_events

runner = CliRunner()


@pytest.fixture(scope="module")
def ingested(tmp_path_factory):
    out = tmp_path_factory.mktemp("parquet")
    ingest_auth(SYNTHETIC_AUTH_FILE, out)
    ingest_redteam(SYNTHETIC_REDTEAM_FILE, out)
    return out


def test_parse_splits():
    assert parse_splits(["fit:0-1", "test:2-2"]) == [Split("fit", 0, 1), Split("test", 2, 2)]


@pytest.mark.parametrize(
    ("specs", "message"),
    [
        ([], "at least one"),
        (["fit0-1"], "expected name:first-last"),
        (["fit:3-1"], "before first day"),
        (["fit:0-2", "test:2-3"], "not after"),
        (["a:0-1", "a:2-3"], "used twice"),
    ],
)
def test_parse_splits_rejects_bad_specs(specs, message):
    with pytest.raises(ValueError, match=message):
        parse_splits(specs)


def test_summarize_splits_matches_pandas(ingested):
    rows = summarize_splits(ingested, parse_splits(["fit:0-0", "rest:1-2"]))
    auth = load_auth_events(SYNTHETIC_AUTH_FILE)
    rt = load_redteam_events(SYNTHETIC_REDTEAM_FILE)
    auth_day = auth["timestamp"] // 86400
    rt["day"] = rt["timestamp"] // 86400
    seen: set[str] = set()
    for row, (lo, hi) in zip(rows, [(0, 0), (1, 2)], strict=True):
        part = rt[(rt["day"] >= lo) & (rt["day"] <= hi)]
        users = set(part["user"])
        assert row["auth_events"] == int(((auth_day >= lo) & (auth_day <= hi)).sum())
        assert row["redteam_events"] == len(part)
        assert row["redteam_users"] == len(users)
        assert row["redteam_user_days"] == len(part.drop_duplicates(["user", "day"]))
        assert row["redteam_users_new"] == len(users - seen)
        seen |= users
    assert sum(r["auth_events"] for r in rows) == len(auth)
    assert "| fit | 0-0 |" in render_markdown(rows)


def test_splits_command(ingested):
    result = runner.invoke(
        app, ["splits", "--parquet-dir", str(ingested), "--split", "a:0-1", "--split", "b:2-2"]
    )
    assert result.exit_code == 0, result.output
    assert "| a | 0-1 |" in result.output
    assert "| b | 2-2 |" in result.output


def test_splits_command_default_and_errors(ingested, tmp_path):
    assert runner.invoke(app, ["splits", "--parquet-dir", str(ingested)]).exit_code == 0
    bad = runner.invoke(app, ["splits", "--parquet-dir", str(ingested), "--split", "x"])
    assert bad.exit_code == 2
    missing = runner.invoke(app, ["splits", "--parquet-dir", str(tmp_path)])
    assert missing.exit_code == 1
