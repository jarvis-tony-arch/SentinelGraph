import pytest
from typer.testing import CliRunner

from sentinelgraph import __version__
from sentinelgraph.cli import app
from sentinelgraph.config.settings import SYNTHETIC_AUTH_FILE, SYNTHETIC_REDTEAM_FILE

runner = CliRunner()


def test_version():
    result = runner.invoke(app, ["--version"])
    assert result.exit_code == 0
    assert __version__ in result.output


def test_run_synthetic(tmp_path):
    result = runner.invoke(
        app,
        [
            "run",
            "--synthetic",
            "--output-dir",
            str(tmp_path),
            "--threshold",
            "6",
            "--contamination",
            "0.03",
            "--nrows",
            "20000",
            "--json-logs",
        ],
    )
    assert result.exit_code == 0, result.output
    assert "SentinelGraph Security Report" in result.output
    assert (tmp_path / "report.txt").is_file()


def test_run_explicit_files_no_save(tmp_path):
    result = runner.invoke(
        app,
        [
            "run",
            "--auth-file",
            str(SYNTHETIC_AUTH_FILE),
            "--redteam-file",
            str(SYNTHETIC_REDTEAM_FILE),
            "--no-save",
            "--no-eval",
            "--include-machine-accounts",
            "--verbose",
            "--output-dir",
            str(tmp_path / "unused"),
        ],
    )
    assert result.exit_code == 0, result.output
    assert not (tmp_path / "unused").exists()


def test_run_missing_file(tmp_path):
    result = runner.invoke(app, ["run", "--auth-file", str(tmp_path / "missing.gz")])
    assert result.exit_code == 1
    assert "--synthetic" in result.output


def test_run_rejects_bad_contamination():
    result = runner.invoke(app, ["run", "--synthetic", "--contamination", "0.9"])
    assert result.exit_code != 0


@pytest.mark.parametrize(
    ("command", "phase"),
    [
        ("build-features", 4),
        ("train", 6),
        ("evaluate", 3),
        ("explain", 7),
        ("stream", 10),
        ("serve", 11),
    ],
)
def test_planned_commands_fail_honestly(command, phase):
    result = runner.invoke(app, [command])
    assert result.exit_code == 2
    assert f"Phase {phase}" in result.output


def test_make_synthetic_is_deterministic(tmp_path):
    result = runner.invoke(app, ["make-synthetic", "--output-dir", str(tmp_path)])
    assert result.exit_code == 0, result.output
    for fixture in (SYNTHETIC_AUTH_FILE, SYNTHETIC_REDTEAM_FILE):
        assert (tmp_path / fixture.name).read_bytes() == fixture.read_bytes()


def test_ingest_and_profile_commands(tmp_path):
    out = tmp_path / "parquet"
    args = ["ingest", "--synthetic", "--output-dir", str(out), "--start-day", "0", "--end-day", "2"]
    result = runner.invoke(app, args)
    assert result.exit_code == 0, result.output
    assert "27,129 rows written" in result.output
    assert (out / "redteam.parquet").is_file()

    again = runner.invoke(app, args)  # refuses to overwrite silently
    assert again.exit_code == 1
    assert "already exists" in again.output
    assert runner.invoke(app, [*args, "--overwrite", "--skip-redteam"]).exit_code == 0

    report = runner.invoke(
        app, ["profile", "--parquet-dir", str(out), "--output-dir", str(tmp_path / "res")]
    )
    assert report.exit_code == 0, report.output
    assert "## Red team" in report.output
    assert (tmp_path / "res" / "data_profile.json").is_file()


def test_ingest_missing_file(tmp_path):
    result = runner.invoke(
        app, ["ingest", "--auth-file", str(tmp_path / "nope.gz"), "--output-dir", str(tmp_path)]
    )
    assert result.exit_code == 1
    assert "--synthetic" in result.output


def test_profile_missing_data(tmp_path):
    result = runner.invoke(app, ["profile", "--parquet-dir", str(tmp_path)])
    assert result.exit_code == 1
