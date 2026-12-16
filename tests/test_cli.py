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
        ("ingest", 2),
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
