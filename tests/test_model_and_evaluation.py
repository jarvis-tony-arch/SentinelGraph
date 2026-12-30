import numpy as np
import pandas as pd
import pytest

from sentinelgraph.config.settings import DEFAULT_MODEL_FEATURES as MODEL_FEATURES
from sentinelgraph.evaluation.metrics import evaluate_detections
from sentinelgraph.features.user_features import build_user_features
from sentinelgraph.labels.redteam import compromised_users
from sentinelgraph.models.anomaly_detector import (
    load_model,
    save_model,
    score_users,
    train_anomaly_detector,
)


@pytest.fixture
def user_features():
    rng = np.random.default_rng(0)
    n = 200
    df = pd.DataFrame({col: rng.poisson(5, size=n).astype(float) for col in MODEL_FEATURES})
    df.insert(0, "source_user", [f"U{i}@DOM1" for i in range(n)])
    # Two obvious outliers
    df.loc[0, MODEL_FEATURES] = 500
    df.loc[1, MODEL_FEATURES] = 400
    return df


def test_model_flags_outliers(user_features):
    model = train_anomaly_detector(user_features, contamination=0.01)
    scored = score_users(model, user_features)
    assert {"anomaly_score", "is_anomaly"} <= set(scored.columns)
    assert scored["anomaly_score"].is_monotonic_decreasing
    assert set(scored.head(2)["source_user"]) == {"U0@DOM1", "U1@DOM1"}
    assert scored["is_anomaly"].sum() == 2
    # Input must not be mutated
    assert "anomaly_score" not in user_features.columns


def test_model_is_deterministic(user_features):
    a = score_users(train_anomaly_detector(user_features), user_features)
    b = score_users(train_anomaly_detector(user_features), user_features)
    pd.testing.assert_frame_equal(a, b)


def test_model_save_load_roundtrip(tmp_path, user_features):
    model = train_anomaly_detector(user_features)
    path = tmp_path / "models" / "model.joblib"
    save_model(model, path)
    restored = load_model(path)
    np.testing.assert_allclose(
        model.score_samples(user_features[MODEL_FEATURES]),
        restored.score_samples(user_features[MODEL_FEATURES]),
    )


def test_model_requires_two_users(user_features):
    with pytest.raises(ValueError):
        train_anomaly_detector(user_features.head(1))


def _scored(flags, scores):
    return pd.DataFrame(
        {
            "source_user": [f"U{i}" for i in range(len(flags))],
            "is_anomaly": flags,
            "anomaly_score": scores,
        }
    )


def test_evaluate_detections_metrics():
    scored = _scored([True, True, False, False], [0.9, 0.8, 0.7, 0.1])
    result = evaluate_detections(
        scored, {"U0", "U2", "U_missing"}, flagged_by_rules={"U2"}, top_k=2
    )
    assert result["redteam_users_total"] == 3
    assert result["redteam_users_observed"] == 2
    assert result["true_positives"] == 1
    assert result["precision"] == pytest.approx(0.5)
    assert result["recall"] == pytest.approx(0.5)
    assert result["f1"] == pytest.approx(0.5)
    assert result["precision_at_2"] == pytest.approx(0.5)
    assert result["roc_auc"] == pytest.approx(0.75)
    assert result["rule_recall"] == pytest.approx(0.5)
    assert result["detected_redteam_users"] == ["U0"]
    assert result["missed_redteam_users"] == ["U2"]


def test_evaluate_detections_no_observed_redteam():
    scored = _scored([True, False], [0.9, 0.1])
    result = evaluate_detections(scored, {"Ux"})
    assert result["recall"] == 0.0
    assert "roc_auc" not in result


def test_compromised_users():
    redteam = pd.DataFrame({"user": ["U1@DOM1", "U1@DOM1", "U2@DOM1"]})
    assert compromised_users(redteam) == {"U1@DOM1", "U2@DOM1"}


def test_planted_lateral_movement_attacker_ranks_first(lateral_movement_events):
    """The planted attacker touches many hosts; the model must rank it top."""
    features = build_user_features(lateral_movement_events)
    scored = score_users(train_anomaly_detector(features, contamination=0.05), features)
    assert scored.loc[0, "source_user"] == "ATTACKER@DOM1"
    assert scored.loc[0, "is_anomaly"]
