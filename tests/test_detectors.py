import json

import numpy as np
import pandas as pd
import pytest
from typer.testing import CliRunner

from sentinelgraph.cli import app
from sentinelgraph.config.settings import (
    SYNTHETIC_AUTH_FILE,
    SYNTHETIC_REDTEAM_FILE,
    SYNTHETIC_SPLITS,
    DetectorsConfig,
    EvaluationConfig,
    Settings,
    TrackingConfig,
)
from sentinelgraph.evaluation import detector_suite, tracking
from sentinelgraph.evaluation.detector_suite import (
    METHODS,
    POOL,
    run_detector_suite,
    select_weights,
    suite_members,
    weight_grid,
)
from sentinelgraph.ingest.chunked import ingest_auth, ingest_redteam
from sentinelgraph.models.baselines import ColumnRanking
from sentinelgraph.models.detectors import (
    AutoencoderRanking,
    CachedDetector,
    COPODRanking,
    ECODRanking,
    LOFRanking,
)
from sentinelgraph.models.ensemble import RankAverage

runner = CliRunner()
COLS = [f"f{i}" for i in range(5)]


def _frame(rng, n):
    x = rng.poisson([1, 3, 0.2, 8, 2], size=(n, 5)).astype(float)
    x[:, 4] *= -1  # one negatively skewed column
    frame = pd.DataFrame(x, columns=COLS)
    frame["day"] = np.arange(n) % 3
    frame["user"] = [f"U{i}" for i in range(n)]
    return frame


@pytest.fixture(scope="module")
def data():
    rng = np.random.default_rng(0)
    train, test = _frame(rng, 400), _frame(rng, 30)
    test.loc[0, COLS] = [20, 0, 5, 40, -30]  # an obvious outlier
    return train, test


@pytest.fixture(scope="module")
def ingested(tmp_path_factory):
    out = tmp_path_factory.mktemp("parquet")
    ingest_auth(SYNTHETIC_AUTH_FILE, out)
    ingest_redteam(SYNTHETIC_REDTEAM_FILE, out)
    return out


def _settings(tmp_path=None):
    settings = Settings()
    settings.evaluation = EvaluationConfig(
        splits=dict(SYNTHETIC_SPLITS), seeds=[0, 1], bootstrap_samples=30
    )
    settings.detectors = DetectorsConfig(autoencoder_max_iter=50)
    if tmp_path is not None:
        settings.tracking = TrackingConfig(uri=f"sqlite:///{tmp_path / 'mlflow.db'}")
    return settings


# --------------------------------------------------------------------------- #
# Detectors
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("ours, reference", [(ECODRanking, "ECOD"), (COPODRanking, "COPOD")])
def test_ecod_copod_match_pyod_one_row_at_a_time(data, ours, reference):
    """Same scores as PyOD's reference, scored against the fit window alone."""
    pyod_models = pytest.importorskip("pyod.models")
    module = __import__(f"pyod.models.{reference.lower()}", fromlist=[reference])
    train, test = data
    model = ours(COLS).fit(train, 0)
    x_train = model._prep.transform(train[COLS].to_numpy(float))
    x_test = model._prep.transform(test[COLS].to_numpy(float))
    ref = getattr(module, reference)().fit(x_train)
    expected = [ref.decision_function(x_test[i : i + 1])[0] for i in range(len(x_test))]
    assert np.allclose(model.score(test), expected)
    assert pyod_models is not None


@pytest.mark.parametrize("make", [ECODRanking, COPODRanking])
def test_ecod_copod_score_each_row_on_its_own(data, make):
    """A row's score must not depend on the other rows scored with it (no leakage)."""
    train, test = data
    model = make(COLS).fit(train, 0)
    together = model.score(test)
    alone = np.array([model.score(test.iloc[[i]])[0] for i in range(len(test))])
    assert np.allclose(together, alone)


@pytest.mark.parametrize(
    "make",
    [
        lambda: ECODRanking(COLS),
        lambda: COPODRanking(COLS),
        lambda: LOFRanking(COLS, n_neighbors=10),
        lambda: AutoencoderRanking(COLS, hidden=(8, 2, 8), max_iter=300),
    ],
)
def test_detectors_rank_the_outlier_first(data, make):
    train, test = data
    scores = make().fit(train, 0).score(test)
    assert scores.shape == (len(test),) and np.isfinite(scores).all()
    assert int(np.argmax(scores)) == 0


def test_stochastic_detectors_are_reproducible_per_seed(data):
    train, test = data
    for make in (lambda: LOFRanking(COLS, max_fit_rows=200), lambda: AutoencoderRanking(COLS)):
        a = make().fit(train, 3).score(test)
        b = make().fit(train, 3).score(test)
        c = make().fit(train, 4).score(test)
        assert np.array_equal(a, b) and not np.array_equal(a, c)


def test_preprocessing_uses_the_fit_window_only(data):
    train, test = data
    model = ECODRanking(COLS).fit(train, 0)
    before = model.score(test)
    model.score(pd.concat([test] * 3))  # scoring never refits anything
    assert np.array_equal(model.score(test), before)
    assert model._sorted.shape == (len(train), len(COLS))


def test_cached_detector_fits_once_per_seed_and_window(data):
    train, test = data
    calls = []

    class Counting(ColumnRanking):
        def fit(self, train, seed):
            calls.append(seed)
            return super().fit(train, seed)

    cached = CachedDetector(Counting("c", "f0"))
    for seed in (0, 0, 1, 0):
        cached.fit(train, seed)
    assert calls == [0, 1]
    cached.fit(train.iloc[:100], 0)  # a different window is fitted afresh
    assert calls == [0, 1, 0]
    cached.fit(train, 0)
    assert np.array_equal(cached.score(test), test["f0"].to_numpy())


# --------------------------------------------------------------------------- #
# Ensemble and weight selection
# --------------------------------------------------------------------------- #
def test_weighted_rank_average():
    rows = pd.DataFrame({"day": [0, 0, 0], "a": [1, 2, 3], "b": [3, 2, 1]})
    members = [ColumnRanking("a", "a"), ColumnRanking("b", "b")]
    equal = RankAverage("e", members).fit(rows, 0).score(rows)
    assert np.allclose(equal, 2 / 3)
    only_a = RankAverage("e", members, [1, 0]).fit(rows, 0).score(rows)
    assert np.allclose(only_a, [1 / 3, 2 / 3, 1])
    mostly_a = RankAverage("e", members, [3, 1]).score(rows)
    assert np.argmax(mostly_a) == 2
    for bad in ([1], [0, 0], [-1, 2]):
        with pytest.raises(ValueError):
            RankAverage("e", members, bad)


def test_weight_grid_drops_scaled_duplicates_and_small_ensembles():
    grid = weight_grid(3, [0, 1, 2], 2)
    assert all((w > 0).sum() >= 2 for w in grid)
    normalised = {tuple(np.round(w / w.sum(), 6)) for w in grid}
    assert len(normalised) == len(grid)
    assert [1, 1, 0] in grid.tolist() and [2, 2, 0] not in grid.tolist()
    assert (grid[0] > 0).sum() == 2  # fewer members come first


def test_weights_are_chosen_without_the_test_window(ingested, tmp_path):
    from sentinelgraph.evaluation.graph_compare import load_joined_features
    from sentinelgraph.labels.redteam import load_redteam_parquet, user_day_labels

    settings = _settings()
    features, _ = load_joined_features(settings, ingested, tmp_path / "f", tmp_path / "g")
    labels = user_day_labels(load_redteam_parquet(ingested))
    members = suite_members(settings.detectors)
    chosen = select_weights(members, features, labels, settings)
    # Destroying every test-window row and label leaves the choice unchanged.
    test_first, test_last = settings.evaluation.splits["test"]
    in_test = features["day"].between(test_first, test_last)
    scrambled = features.copy()
    numeric = scrambled.select_dtypes("number").columns.difference(["day"])
    scrambled[numeric] = scrambled[numeric].astype(float)
    rng = np.random.default_rng(1)
    scrambled.loc[in_test, numeric] = rng.random((int(in_test.sum()), len(numeric)))
    kept = labels[~labels["day"].between(test_first, test_last)]
    again = select_weights(suite_members(settings.detectors), scrambled, kept, settings)
    assert again["weights"] == chosen["weights"]
    assert set(chosen["weights"]) == set(POOL)
    assert sum(w > 0 for w in chosen["weights"].values()) >= 2


# --------------------------------------------------------------------------- #
# End to end, CLI and MLflow
# --------------------------------------------------------------------------- #
def test_detector_suite_end_to_end(ingested, tmp_path):
    paths, results = run_detector_suite(
        _settings(), ingested, tmp_path / "f", tmp_path / "g", tmp_path / "out"
    )
    assert all(p.is_file() for p in paths.values())
    assert list(results["methods"]) == METHODS
    table = results["final_test_table"]
    assert [r["method"] for r in table] == METHODS
    assert all("ci" in r["pr_auc"] for r in table)
    by_name = {r["method"]: r for r in table}
    assert by_name[detector_suite.REFERENCE]["vs_reference"] is None
    assert by_name[detector_suite.BAR]["vs_bar"] is None
    assert by_name["ecod"]["vs_bar"]["baseline"] == detector_suite.BAR
    summary = json.loads(paths["summary"].read_text())
    assert summary["run"]["git_commit"] == results["run"]["git_commit"]
    text = paths["markdown"].read_text()
    assert "Final results on the test window" in text and "ensemble_validated" in text
    # The planted attack is easy: every spec detector but random finds it.
    assert results["methods"]["ecod"]["test"]["pr_auc"]["mean"] > 0.5


def test_tracking_is_skipped_when_off_or_missing(monkeypatch):
    results = {"methods": {}, "run": {}}
    assert tracking.log_run(TrackingConfig(enabled=False), "x", results, {}, {}) is None
    monkeypatch.setattr(tracking, "mlflow_available", lambda: False)
    assert tracking.log_run(TrackingConfig(), "x", results, {}, {}) is None


def test_flatten_and_metrics():
    flat = tracking.flatten("", {"a": {"b": 1, "c": [1, 2]}, "d": [{"e": 3}]})
    assert flat == {"a.b": 1, "a.c": [1, 2], "d.0.e": 3}
    nan = float("nan")
    results = {
        "methods": {
            "m": {
                s: {
                    k: {"mean": v}
                    for k, v in zip(tracking.TRACKED_METRICS, [0.5, nan, None, 2], strict=True)
                }
                for s in ("validate", "test")
            }
        }
    }
    metrics = tracking.run_metrics(results)
    assert metrics == {
        "validate.m.pr_auc": 0.5,
        "validate.m.users_caught_at_50": 2.0,
        "test.m.pr_auc": 0.5,
        "test.m.users_caught_at_50": 2.0,
    }


def test_detectors_command(ingested, tmp_path, monkeypatch):
    monkeypatch.setattr(tracking, "mlflow_available", lambda: False)
    monkeypatch.setenv("SENTINELGRAPH_DETECTORS__AUTOENCODER_MAX_ITER", "50")
    out = tmp_path / "out"
    result = runner.invoke(app, ["detectors", "--synthetic", "--output-dir", str(out)])
    assert result.exit_code == 0, result.output
    assert (out / "comparison.md").is_file() and "MLflow run" not in result.output
    assert detector_suite.REFERENCE in result.output


def test_mlflow_logs_params_metrics_and_artifacts(ingested, tmp_path):
    mlflow = pytest.importorskip("mlflow")
    settings = _settings(tmp_path)
    paths, results = run_detector_suite(
        settings, ingested, tmp_path / "f", tmp_path / "g", tmp_path / "out"
    )
    params = {"evaluation": settings.evaluation.model_dump(mode="json")}
    run_id = tracking.log_run(settings.tracking, "detectors_synthetic", results, params, paths)
    assert run_id
    run = mlflow.MlflowClient(tracking_uri=settings.tracking.uri).get_run(run_id)
    assert run.data.tags["git_commit"] == (results["run"]["git_commit"] or "unknown")
    assert run.data.params["evaluation.seeds"] == "[0, 1]"
    assert run.data.metrics["test.ensemble_validated.pr_auc"] == pytest.approx(
        results["methods"]["ensemble_validated"]["test"]["pr_auc"]["mean"]
    )
    artifacts = {a.path for a in mlflow.MlflowClient(settings.tracking.uri).list_artifacts(run_id)}
    assert {"metrics.json", "comparison.md"} <= artifacts
