import json

import pytest

from src.config.settings import SAMPLE_AUTH_FILE, SAMPLE_REDTEAM_FILE
from src.pipeline import PipelineConfig, main, parse_args, run_pipeline


@pytest.fixture
def sample_config(tmp_path):
    return PipelineConfig(
        auth_file=SAMPLE_AUTH_FILE,
        redteam_file=SAMPLE_REDTEAM_FILE,
        output_dir=tmp_path / "out",
    )


def test_pipeline_on_sample_data(sample_config):
    result = run_pipeline(sample_config)

    assert result.summary["total_events"] > 0
    assert not result.scored_users["source_user"].str.contains(r"\$").any()
    assert result.evaluation is not None
    # The synthetic red team is designed to be detectable.
    assert result.evaluation["recall"] >= 0.8
    assert result.evaluation["roc_auc"] >= 0.9

    files = result.output_files
    for key in ["user_scores", "anomalies", "alerts", "summary", "report", "model", "evaluation"]:
        assert files[key].is_file(), key
    alerts = json.loads(files["alerts"].read_text())
    assert alerts and {"severity", "user", "failed_logins"} <= set(alerts[0])


def test_pipeline_without_saving_or_eval(sample_config):
    sample_config.save_outputs = False
    sample_config.redteam_file = None
    sample_config.nrows = 5000
    result = run_pipeline(sample_config)
    assert result.evaluation is None
    assert result.output_files == {}
    assert not sample_config.output_dir.exists()


def test_cli_sample_run(tmp_path, capsys):
    assert main(["--sample", "--output-dir", str(tmp_path)]) == 0
    assert "SentinelGraph Security Report" in capsys.readouterr().out
    assert (tmp_path / "report.txt").is_file()


def test_cli_missing_file(tmp_path):
    assert main(["--auth-file", str(tmp_path / "missing.gz"), "--no-save"]) == 1


@pytest.mark.parametrize("argv", [["--contamination", "0.9"], ["--nrows", "0"]])
def test_cli_rejects_bad_arguments(argv):
    with pytest.raises(SystemExit):
        parse_args(argv)
