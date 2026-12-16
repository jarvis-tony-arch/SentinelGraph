import json

from sentinelgraph.pipeline import run_pipeline


def test_pipeline_on_synthetic_data(synthetic_settings):
    result = run_pipeline(synthetic_settings)

    assert result.summary["total_events"] > 0
    assert not result.scored_users["source_user"].str.contains(r"\$").any()
    assert result.evaluation is not None
    # The synthetic red team is designed to be detectable; this checks the
    # plumbing, not model quality.
    assert result.evaluation["recall"] >= 0.8

    files = result.output_files
    for key in ["user_scores", "anomalies", "alerts", "summary", "report", "model", "evaluation"]:
        assert files[key].is_file(), key
    alerts = json.loads(files["alerts"].read_text())
    assert alerts
    assert {"severity", "user", "failed_logins"} <= set(alerts[0])
    assert "NOT a held-out evaluation" in result.report


def test_pipeline_without_saving_or_eval(synthetic_settings):
    synthetic_settings.data.nrows = 5000
    result = run_pipeline(synthetic_settings, evaluate=False, save=False)
    assert result.evaluation is None
    assert result.output_files == {}
    assert not synthetic_settings.paths.processed_dir.exists()


def test_pipeline_with_machine_accounts(synthetic_settings):
    synthetic_settings.data.include_machine_accounts = True
    result = run_pipeline(synthetic_settings, evaluate=False, save=False)
    assert result.scored_users["source_user"].str.contains(r"\$").any()
