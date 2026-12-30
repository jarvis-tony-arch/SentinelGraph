import json

import numpy as np
import pytest
from typer.testing import CliRunner

from sentinelgraph.cli import app
from sentinelgraph.config.settings import (
    SYNTHETIC_AUTH_FILE,
    SYNTHETIC_REDTEAM_FILE,
    SYNTHETIC_SPLITS,
    EvaluationConfig,
    Settings,
)
from sentinelgraph.evaluation.ablation import (
    PHASE3_IF,
    ablation_detectors,
    cumulative_steps,
    run_ablation,
)
from sentinelgraph.evaluation.harness import evaluate_detectors, paired_difference
from sentinelgraph.features.daily import FEATURE_COLUMNS, FEATURE_FAMILIES, build_user_day_features
from sentinelgraph.ingest.chunked import ingest_auth, ingest_redteam
from sentinelgraph.labels.redteam import load_redteam_parquet, user_day_labels
from sentinelgraph.models.anomaly_detector import signed_log1p
from sentinelgraph.models.baselines import ColumnRanking, RandomRanking

runner = CliRunner()


@pytest.fixture(scope="module")
def ingested(tmp_path_factory):
    out = tmp_path_factory.mktemp("parquet")
    ingest_auth(SYNTHETIC_AUTH_FILE, out)
    ingest_redteam(SYNTHETIC_REDTEAM_FILE, out)
    return out


def _settings(**evaluation):
    settings = Settings()
    settings.evaluation = EvaluationConfig(
        splits=dict(SYNTHETIC_SPLITS), seeds=[0, 1], bootstrap_samples=30, **evaluation
    )
    return settings


def test_cumulative_steps_add_one_family_at_a_time():
    steps = cumulative_steps()
    assert [name for name, _ in steps] == [
        "if_1_volume",
        "if_2_+temporal",
        "if_3_+novelty",
        "if_4_+diversity",
        "if_5_+peer",
    ]
    for (_, before), (_, after), family in zip(
        steps, steps[1:], list(FEATURE_FAMILIES)[1:], strict=False
    ):
        assert after == before + FEATURE_FAMILIES[family]
    assert sorted(steps[-1][1]) == sorted(FEATURE_COLUMNS)
    names = [d.name for d in ablation_detectors()]
    assert len(names) == len(set(names))


def test_signed_log1p_keeps_counts_and_mirrors_negatives():
    x = np.array([-3.0, 0.0, 2.0])
    assert np.allclose(signed_log1p(x), [-np.log1p(3), 0, np.log1p(2)])


def test_paired_difference_is_paired(ingested):
    features = build_user_day_features(ingested, 0, 2)
    labels = user_day_labels(load_redteam_parquet(ingested))
    cfg = _settings().evaluation
    detectors = [
        RandomRanking(),
        ColumnRanking("a", "unique_destination_computers"),
        ColumnRanking("b", "unique_destination_computers"),
    ]
    run = evaluate_detectors(features, labels, detectors, cfg)
    same = paired_difference(run, "validate", "a", "b", 0.95)
    assert same["delta_pr_auc"] == 0
    assert same["ci"] == [0.0, 0.0]  # identical rankings on identical resamples
    better = paired_difference(run, "validate", "a", "random", 0.95)
    assert better["delta_pr_auc"] > 0
    assert better["ci"][0] > 0
    assert better["share_of_resamples_better"] == 1.0


def test_run_ablation_writes_reports(ingested, tmp_path):
    paths, _ = run_ablation(_settings(), ingested, tmp_path / "features", tmp_path / "out")
    assert all(p.is_file() for p in paths.values())
    stored = json.loads(paths["json"].read_text())
    ab = stored["ablation"]
    assert ab["order"] == list(FEATURE_FAMILIES)
    assert ab["steps"]["validate"][0]["better"] == "if_1_volume"
    assert ab["steps"]["validate"][0]["baseline"] == "random"
    assert ab["steps"]["test"][1]["baseline"] == "if_1_volume"
    selected = ab["selected_on_validation"]
    best = max(
        (name for name, _ in cumulative_steps()),
        key=lambda n: stored["methods"][n]["validate"]["pr_auc"]["mean"],
    )
    assert selected["step"] == best
    assert PHASE3_IF in stored["methods"]
    summary = json.loads(paths["summary"].read_text())
    assert summary["ablation"] == stored["ablation"]
    assert summary["data"] == stored["data"]
    assert "per_seed" not in summary["pr_auc"]["random"]["test"]
    assert not summary["run"]["features"].startswith("/")
    text = paths["markdown"].read_text()
    assert "## Selected on validation" in text
    assert "## Single features used directly as rankings" in text


def test_ablate_command(tmp_path):
    result = runner.invoke(
        app,
        ["ablate", "--synthetic", "--output-dir", str(tmp_path)],
    )
    assert result.exit_code == 0, result.output
    assert (tmp_path / "ablation.md").is_file()
    assert (tmp_path / "ablation.png").is_file()


def test_ablate_command_reports_missing_data(tmp_path):
    result = runner.invoke(app, ["ablate", "--parquet-dir", str(tmp_path / "nothing")])
    assert result.exit_code == 1
