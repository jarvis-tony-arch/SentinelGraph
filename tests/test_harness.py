import json

import numpy as np
import pandas as pd
import pytest
from pydantic import ValidationError
from sklearn.metrics import average_precision_score, roc_auc_score
from typer.testing import CliRunner

from sentinelgraph.cli import app
from sentinelgraph.config.settings import (
    SYNTHETIC_AUTH_FILE,
    SYNTHETIC_REDTEAM_FILE,
    SYNTHETIC_SPLITS,
    EvaluationConfig,
    Settings,
)
from sentinelgraph.evaluation.comparison import render_markdown, write_results
from sentinelgraph.evaluation.harness import _alerts, evaluate_detectors
from sentinelgraph.evaluation.run import ensure_features, run_evaluation
from sentinelgraph.features.daily import build_user_day_features
from sentinelgraph.ingest.chunked import ingest_auth, ingest_redteam
from sentinelgraph.labels.redteam import load_redteam_parquet, user_day_labels
from sentinelgraph.models.baselines import ColumnRanking, baseline_detectors

runner = CliRunner()


@pytest.fixture(scope="module")
def ingested(tmp_path_factory):
    out = tmp_path_factory.mktemp("parquet")
    ingest_auth(SYNTHETIC_AUTH_FILE, out)
    ingest_redteam(SYNTHETIC_REDTEAM_FILE, out)
    return out


@pytest.fixture(scope="module")
def features(ingested):
    return build_user_day_features(ingested, 0, 2)


@pytest.fixture(scope="module")
def labels(ingested):
    return user_day_labels(load_redteam_parquet(ingested))


def _cfg(**kw):
    return EvaluationConfig(**{"splits": dict(SYNTHETIC_SPLITS), "bootstrap_samples": 50, **kw})


# --------------------------------------------------------------------------- #
# Features: no look-ahead
# --------------------------------------------------------------------------- #
def test_features_never_use_later_days(ingested, features):
    early = build_user_day_features(ingested, 0, 1)
    full = features[features["day"] <= 1].reset_index(drop=True)
    pd.testing.assert_frame_equal(early, full)


def test_first_seen_uses_only_earlier_days(features):
    day0 = features[features["day"] == 0]
    # No history before the first day: every destination is first-seen.
    assert (day0["first_seen_destinations"] == day0["unique_destination_computers"]).all()
    later = features[features["day"] > 0]
    assert (later["first_seen_destinations"] <= later["unique_destination_computers"]).all()


def test_feature_builder_rejects_bad_input(ingested):
    with pytest.raises(ValueError, match="population"):
        build_user_day_features(ingested, 0, 2, population="robots")
    with pytest.raises(ValueError, match="No ingested days"):
        build_user_day_features(ingested, 10, 12)


# --------------------------------------------------------------------------- #
# Top-K alerts
# --------------------------------------------------------------------------- #
def test_alerts_pick_top_k_per_day():
    scores = np.array([5, 1, 3, 9, 2, 7], dtype=float)
    day = np.array([0, 0, 0, 1, 1, 1])
    alerted = _alerts(scores, day, 2, tie=np.zeros(6))
    assert alerted.tolist() == [True, False, True, True, False, True]


def test_alerts_break_ties_with_the_tie_key():
    scores = np.zeros(4)
    day = np.zeros(4, dtype=int)
    alerted = _alerts(scores, day, 1, tie=np.array([0.9, 0.1, 0.5, 0.7]))
    assert alerted.tolist() == [False, True, False, False]


# --------------------------------------------------------------------------- #
# Harness on hand-made data
# --------------------------------------------------------------------------- #
def _toy():
    # day 0 = fit; day 1 = validate; day 2 = test. Three users per day.
    rows = []
    for day in range(3):
        for user, value in (("A", 1), ("B", 5), ("C", 3)):
            rows.append({"day": day, "user": user, "x": value + (day == 2 and user == "A") * 9})
    features = pd.DataFrame(rows)
    labels = pd.DataFrame(
        {
            "user": ["B", "A"],
            "day": [1, 2],
            "redteam_events": [3, 1],
            "first_redteam_ts": [86400 + 3600, 2 * 86400 + 7200],
        }
    )
    return features, labels


def test_harness_metrics_on_toy_data():
    features, labels = _toy()
    run = evaluate_detectors(features, labels, [ColumnRanking("x", "x")], _cfg(budgets=[1]))
    val = run.results["methods"]["x"]["validate"]
    test = run.results["methods"]["x"]["test"]
    assert val["pr_auc"]["mean"] == 1.0
    assert val["precision_at_1"]["mean"] == 1.0
    assert val["users_caught_at_1"]["mean"] == 1
    # Alert at the end of day 1; first event at 01:00 -> 23 hours.
    assert val["median_ttd_hours_at_1"]["mean"] == pytest.approx(23.0)
    assert test["median_ttd_hours_at_1"]["mean"] == pytest.approx(22.0)
    # B was positive in validation, so in test A is the only (and new) user.
    assert run.results["data"]["test"]["positive_users_new"] == 1
    assert test["users_caught_new_at_1"]["mean"] == 1
    # Deterministic method: no spread across seeds, and the CI collapses.
    assert val["pr_auc"]["std"] == 0.0
    assert val["pr_auc"]["ci"] == [1.0, 1.0]


def test_harness_matches_sklearn(features, labels):
    run = evaluate_detectors(
        features, labels, [ColumnRanking("fails", "failed_events")], _cfg(seeds=[0])
    )
    rows = features[features["day"] == 1].merge(labels, on=["user", "day"], how="left")
    y = rows["redteam_events"].notna()
    got = run.results["methods"]["fails"]["validate"]
    assert got["pr_auc"]["mean"] == pytest.approx(average_precision_score(y, rows["failed_events"]))
    assert got["roc_auc"]["mean"] == pytest.approx(roc_auc_score(y, rows["failed_events"]))


class _SpyDetector:
    """Records what the harness passes to fit and score."""

    name = "spy"
    stochastic = False

    def __init__(self):
        self.fit_days: set[int] = set()
        self.scored_columns: set[str] = set()

    def fit(self, train, seed):
        self.fit_days |= set(train["day"])
        return self

    def score(self, rows):
        self.scored_columns |= set(rows.columns)
        return rows["total_events"].to_numpy(dtype=float)


def test_detectors_fit_on_fit_window_only(features, labels):
    spy = _SpyDetector()
    evaluate_detectors(features, labels, [spy], _cfg(seeds=[0]))
    assert spy.fit_days == {0}


def test_scores_do_not_depend_on_labels(features, labels):
    cfg = _cfg(seeds=[0], bootstrap_samples=0)
    detectors = baseline_detectors(n_estimators=20)
    with_labels = evaluate_detectors(features, labels, detectors, cfg)
    no_labels = evaluate_detectors(features, labels.iloc[0:0], detectors, cfg)
    for name in with_labels.results["methods"]:
        a = with_labels.results["methods"][name]["validate"]["user_pr_auc"]
        b = no_labels.results["methods"][name]["validate"]["user_pr_auc"]
        assert a["mean"] is not None
        assert b["mean"] is None  # no positives -> undefined, but scoring still ran


def test_harness_requires_fit_rows(features, labels):
    cfg = EvaluationConfig(splits={"fit": (5, 5), "validate": (6, 6), "test": (7, 7)})
    with pytest.raises(ValueError, match="fit window"):
        evaluate_detectors(features, labels, baseline_detectors(), cfg)


def test_all_baselines_run_and_beat_random_on_planted_attack(features, labels):
    run = evaluate_detectors(features, labels, baseline_detectors(n_estimators=50), _cfg())
    methods = run.results["methods"]
    assert list(methods) == [
        "random",
        "failed_logins",
        "distinct_destinations",
        "first_seen_destinations",
        "isolation_forest",
    ]
    random_ap = methods["random"]["validate"]["pr_auc"]["mean"]
    assert methods["random"]["validate"]["pr_auc"]["std"] > 0
    for name in ("failed_logins", "first_seen_destinations", "isolation_forest"):
        assert methods[name]["validate"]["pr_auc"]["mean"] > random_ap
    low, high = methods["random"]["validate"]["pr_auc"]["ci"]
    assert low <= high


# --------------------------------------------------------------------------- #
# Outputs, config, CLI
# --------------------------------------------------------------------------- #
def test_write_results(features, labels, tmp_path):
    run = evaluate_detectors(features, labels, baseline_detectors(n_estimators=20), _cfg())
    paths = write_results(run, tmp_path)
    assert {"json", "markdown", "png"} <= set(paths)
    text = paths["json"].read_text()
    assert "NaN" not in text
    data = json.loads(text)
    assert data["config"]["splits"]["fit"] == [0, 0]
    md = render_markdown(run.results)
    assert "## Validate (day 1)" in md
    assert "| isolation_forest |" in md
    assert paths["png"].read_bytes()[:4] == b"\x89PNG"


@pytest.mark.parametrize(
    ("splits", "message"),
    [
        ({"fit": (0, 1), "validate": (2, 3)}, "exactly"),
        ({"fit": (0, 1), "validate": (1, 3), "test": (4, 5)}, "start after"),
        ({"fit": (2, 1), "validate": (3, 3), "test": (4, 5)}, "first <= last"),
    ],
)
def test_split_config_is_validated(splits, message):
    with pytest.raises(ValidationError, match=message):
        EvaluationConfig(splits=splits)


def test_budgets_must_be_positive():
    with pytest.raises(ValidationError, match="positive"):
        EvaluationConfig(budgets=[0])


def test_ensure_features_reuses_and_rebuilds(ingested, tmp_path):
    settings = Settings()
    settings.evaluation.splits = dict(SYNTHETIC_SPLITS)
    path = ensure_features(settings, ingested, tmp_path)
    mtime = path.stat().st_mtime_ns
    assert ensure_features(settings, ingested, tmp_path).stat().st_mtime_ns == mtime
    settings.evaluation.splits = {"fit": (0, 0), "validate": (1, 1), "test": (2, 3)}
    rebuilt = ensure_features(settings, ingested, tmp_path)
    manifest = json.loads((tmp_path / "manifest_features.json").read_text())
    assert manifest["last_day"] == 3
    assert rebuilt == path


def test_run_evaluation_end_to_end(ingested, tmp_path):
    settings = Settings()
    settings.evaluation.splits = dict(SYNTHETIC_SPLITS)
    settings.evaluation.bootstrap_samples = 20
    settings.evaluation.seeds = [0, 1]
    paths, results = run_evaluation(settings, ingested, tmp_path / "f", tmp_path / "out")
    assert paths["markdown"].is_file()
    assert results["run"]["runtime_seconds"] >= 0
    assert results["data"]["test"]["positive_users"] == 1


def test_evaluate_and_build_features_commands(ingested, tmp_path, monkeypatch):
    monkeypatch.setenv("SENTINELGRAPH_EVALUATION__BOOTSTRAP_SAMPLES", "20")
    monkeypatch.setenv("SENTINELGRAPH_EVALUATION__SEEDS", "[0]")
    result = runner.invoke(app, ["evaluate", "--synthetic", "--output-dir", str(tmp_path / "e")])
    assert result.exit_code == 0, result.output
    assert "| first_seen_destinations |" in result.output
    assert (tmp_path / "e" / "pr_curves.png").is_file()

    monkeypatch.setenv("SENTINELGRAPH_EVALUATION__SPLITS", json.dumps(SYNTHETIC_SPLITS))
    built = runner.invoke(
        app,
        ["build-features", "--parquet-dir", str(ingested), "--output-dir", str(tmp_path / "f")],
    )
    assert built.exit_code == 0, built.output
    assert "user-days" in built.output
    missing = runner.invoke(app, ["build-features", "--parquet-dir", str(tmp_path / "none")])
    assert missing.exit_code == 1
    no_data = runner.invoke(app, ["evaluate", "--parquet-dir", str(tmp_path / "none")])
    assert no_data.exit_code == 1
