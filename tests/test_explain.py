import ast
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from typer.testing import CliRunner

import sentinelgraph
from sentinelgraph.cli import app
from sentinelgraph.config.settings import (
    SYNTHETIC_AUTH_FILE,
    SYNTHETIC_REDTEAM_FILE,
    SYNTHETIC_SPLITS,
    EvaluationConfig,
    ExplainConfig,
    Settings,
)
from sentinelgraph.explain.reasons import (
    FEATURE_TEXT,
    AlertExplainer,
    format_value,
    reason_text,
    user_baselines,
)
from sentinelgraph.explain.report import daily_alerts, day_thresholds, run_explain
from sentinelgraph.features.daily import FEATURE_COLUMNS
from sentinelgraph.ingest.chunked import ingest_auth, ingest_redteam
from sentinelgraph.models.detectors import COPODRanking, ECODRanking

runner = CliRunner()
PACKAGE_DIR = Path(sentinelgraph.__file__).parent
COLS = ["a", "b", "c", "flat"]


@pytest.fixture(scope="module")
def ingested(tmp_path_factory):
    out = tmp_path_factory.mktemp("parquet")
    ingest_auth(SYNTHETIC_AUTH_FILE, out)
    ingest_redteam(SYNTHETIC_REDTEAM_FILE, out)
    return out


def _settings():
    settings = Settings()
    settings.evaluation = EvaluationConfig(
        splits=dict(SYNTHETIC_SPLITS), seeds=[0], bootstrap_samples=10
    )
    return settings


def _toy(n=300, seed=0):
    rng = np.random.default_rng(seed)
    frame = pd.DataFrame(
        {
            "a": rng.poisson(3, n).astype(float),
            "b": rng.poisson(10, n).astype(float),
            "c": rng.normal(0, 1, n),
            "flat": np.zeros(n),
        }
    )
    frame["user"] = [f"U{i % 30}" for i in range(n)]
    frame["day"] = np.arange(n) // 30
    return frame


def test_every_feature_has_a_sentence():
    assert set(FEATURE_TEXT) == set(FEATURE_COLUMNS)
    for feature in FEATURE_COLUMNS:
        assert format_value(feature, 1.0)


def test_reason_text_reads_like_the_spec():
    text = reason_text("first_seen_destinations", 37, "high", 0.0002, 12, 4.0, 3)
    assert text == (
        "Authenticated to 37 hosts never used before, 9.2× this user's median over the "
        "previous 12 active days (4); top 0.020% of fit-window user-days."
    )
    assert "no earlier activity" in reason_text("failed_events", 3, "high", 0.1, 0, None, 3)
    assert "only 2 earlier" in reason_text("failed_events", 3, "high", 0.1, 2, 1.0, 3)
    assert "median over the previous 5 active days is 0" in reason_text(
        "failed_events", 3, "high", 0.1, 5, 0.0, 3
    )
    # Relative features already compare with the user's past: no ratio clause.
    z = reason_text("z_total_events", 4.2, "high", 0.01, 10, 1.0, 3)
    assert "median" not in z and "+4.2" in z
    beyond = reason_text("failed_events", 9, "high", 0.001, 10, 1.0, 3, beyond_fit=True)
    assert beyond.endswith("higher than every fit-window user-day.")


@pytest.mark.parametrize("maker", [ECODRanking, COPODRanking])
def test_contributions_add_up_and_constant_features_are_ignored(maker):
    train, test = _toy(), _toy(seed=1)
    test.loc[0, "flat"] = 5.0  # a value the fit window never had
    model = maker(COLS).fit(train, 0)
    contrib = model.contributions(test)
    assert np.allclose(contrib.sum(axis=1), model.score(test))
    assert model.constant_features == ["flat"]
    assert np.all(contrib[:, COLS.index("flat")] == 0)


def test_user_baselines_use_earlier_days_only():
    history = pd.DataFrame(
        {"user": ["u"] * 5 + ["v"], "day": [0, 1, 2, 3, 4, 3], "x": [1, 2, 3, 100, 50, 7.0]}
    )
    rows = pd.DataFrame({"user": ["u", "u", "v", "w"], "day": [3, 1, 3, 3], "x": [100, 2, 7, 1.0]})
    median, mad, count = user_baselines(rows, history, ["x"], history_days=30)
    assert count.tolist() == [3, 1, 0, 0]  # never the row's own day or later
    assert median[0, 0] == 2 and mad[0, 0] == 1 and median[1, 0] == 1
    assert np.isnan(median[2, 0]) and np.isnan(median[3, 0])
    median, _, count = user_baselines(rows.iloc[[0]], history, ["x"], history_days=1)
    assert count.tolist() == [1] and median[0, 0] == 3


def test_explainer_names_an_injected_cause():
    train = _toy()
    explainer = AlertExplainer(ExplainConfig(top_reasons=3), COLS).fit(train)
    explainer.features = COLS
    rows = train[train["day"] == 9].copy().reset_index(drop=True)
    for feature, value in (("a", 40.0), ("b", 60.0)):
        injected = rows.iloc[[3]].copy()
        injected[feature] = value
        reasons = explainer.explain(injected, train)[0].reasons
        assert reasons[0].feature == feature and reasons[0].direction == "high"
        assert "higher than every fit-window user-day" in reasons[0].text
    low = rows.iloc[[3]].copy()
    low["c"] = -9.0
    top = explainer.explain(low, train)[0].reasons[0]
    assert top.feature == "c" and top.direction == "low"
    assert all(r.contribution > 0 for r in explainer.explain(rows, train)[0].reasons)


def test_habitual_outliers():
    from sentinelgraph.explain.reasons import Explanation, Reason
    from sentinelgraph.explain.report import habitual_share, is_habitual

    def reason(feature, value, median, days=10, direction="high"):
        return Reason(feature, "f", value, 1.0, 0.5, direction, 0.01, days, median, None, "")

    always = Explanation("u", 5, 1.0, [reason("total_events", 110, 100)])
    changed = Explanation(
        "v", 5, 1.0, [reason("total_events", 110, 100), reason("failed_events", 9, 1)]
    )
    unknown = Explanation(
        "w", 5, 1.0, [reason("total_events", 9, 1, days=1), reason("z_total_events", 4, 0)]
    )
    assert is_habitual(always, 3) is True
    assert is_habitual(changed, 3) is False
    assert is_habitual(unknown, 3) is None
    out = habitual_share([always, changed, unknown], np.array([True, False, True]), 3)
    assert out["alerts_with_baseline"] == 2 and out["habitual"] == 1
    assert out["redteam_alerts_with_baseline"] == 1 and out["redteam_habitual"] == 1


def test_daily_alerts_and_thresholds():
    rows = pd.DataFrame({"day": [0, 0, 0, 1], "user": ["b", "a", "c", "a"]})
    alerts = daily_alerts(rows, np.array([1.0, 1.0, 0.5, 2.0]), k=2)
    assert alerts[["day", "user", "rank"]].values.tolist() == [
        [0, "a", 1],
        [0, "b", 2],
        [1, "a", 1],
    ]
    assert alerts["index"].tolist() == [1, 0, 3]
    th = day_thresholds(rows["day"].to_numpy(), np.array([1.0, 1.0, 0.5, 2.0]), k=2)
    assert th == {0: 0.5, 1: -np.inf}


def test_deletion_check_handles_integer_columns_and_fractional_medians():
    from sentinelgraph.explain.report import deletion_check

    train = _toy()
    train["a"] = train["a"].astype("int64")
    train.loc[:1, "a"] = [1, 2]  # an even count of values: a fractional median is possible
    explainer = AlertExplainer(ExplainConfig(top_reasons=2), COLS).fit(train.iloc[:2])
    rows = train.iloc[2:40].reset_index(drop=True)
    alerts = daily_alerts(rows, explainer.score(rows), k=3)
    expl = explainer.explain(rows.iloc[alerts["index"].to_numpy()], train)
    out = deletion_check(explainer, rows, alerts, expl, k=3, draws=2)
    assert explainer.fit_median["a"] == 1.5 and out["alerts"] == len(alerts)


def test_explain_end_to_end_on_the_planted_attacker(ingested, tmp_path):
    paths, results = run_explain(
        _settings(), ingested, tmp_path / "features", tmp_path / "out", synthetic=True
    )
    assert all(p.is_file() for p in paths.values())
    planted = results["planted"]
    assert planted["alerted"] and planted["rank_in_day"] == 1 and planted["passed"]
    for split in ("validate", "test"):
        s = results["splits"][split]
        assert s["additivity"]["max_abs_error"] < 1e-9
        # The reasons explain the alerts: removing them drops far more alerts.
        assert s["deletion"]["dropped_top_reasons"] > s["deletion"]["dropped_random_features"]
    alerts = json.loads(paths["alerts_json"].read_text())
    assert len(alerts) == sum(results["splits"][s]["alerts"] for s in ("validate", "test"))
    assert all(1 <= len(a["reasons"]) <= 5 for a in alerts)
    text = paths["alerts_markdown"].read_text()
    assert "U180@DOM1, day 2" in text and "red-team user-day" in text


def test_explain_commands(ingested, tmp_path):
    result = runner.invoke(app, ["explain", "--synthetic", "--output-dir", str(tmp_path)])
    assert result.exit_code == 0, result.output
    assert "Sanity checks" in result.output
    result = runner.invoke(app, ["explain", "--synthetic", "--user", "U180@DOM1", "--day", "2"])
    assert result.exit_code == 0, result.output
    assert "U180@DOM1, day 2" in result.output and "  1. " in result.output
    result = runner.invoke(app, ["explain", "--synthetic", "--user", "U180@DOM1"])
    assert result.exit_code == 2
    result = runner.invoke(app, ["explain", "--synthetic", "--user", "nobody", "--day", "2"])
    assert result.exit_code == 1


def test_reasons_never_import_labels():
    for name in ("reasons.py", "__init__.py"):
        tree = ast.parse((PACKAGE_DIR / "explain" / name).read_text(encoding="utf-8"))
        modules = {
            n.module for n in ast.walk(tree) if isinstance(n, ast.ImportFrom) and n.module
        } | {a.name for n in ast.walk(tree) if isinstance(n, ast.Import) for a in n.names}
        assert not any(m.startswith("sentinelgraph.labels") for m in modules)
