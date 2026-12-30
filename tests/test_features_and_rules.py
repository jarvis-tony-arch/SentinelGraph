import pytest

from sentinelgraph.evaluation.report import dataset_summary, format_report
from sentinelgraph.features.user_features import build_user_features
from sentinelgraph.models.rules import classify_severity, detect_failed_login_alerts
from tests.conftest import failed_rows, make_events


def test_user_features_values(events):
    features = build_user_features(events).set_index("source_user")
    u1 = features.loc["U1@DOM1"]
    assert u1["total_events"] == 3
    assert u1["success_events"] == 2
    assert u1["failed_events"] == 1
    assert u1["failure_rate"] == pytest.approx(100 / 3)
    assert u1["unique_source_computers"] == 1
    assert u1["unique_destination_computers"] == 2
    assert u1["unique_authentication_types"] == 2
    assert u1["unique_logon_types"] == 2
    assert u1["cross_user_events"] == 1
    assert u1["active_time_span"] == 8

    u2 = features.loc["U2@DOM1"]
    assert u2["failed_events"] == 0
    assert u2["failure_rate"] == 0
    assert u2["active_time_span"] == 0


def test_user_features_one_row_per_user(events):
    features = build_user_features(events)
    assert features["source_user"].is_unique
    assert len(features) == events["source_user"].nunique()
    assert not features.isna().any().any()


@pytest.mark.parametrize(
    ("count", "expected"),
    [
        (0, None),
        (4, None),
        (5, "MEDIUM"),
        (9, "MEDIUM"),
        (10, "HIGH"),
        (19, "HIGH"),
        (20, "CRITICAL"),
        (500, "CRITICAL"),
    ],
)
def test_classify_severity(count, expected):
    assert classify_severity(count) == expected


def test_failed_login_alerts_all_severities():
    # Regression test: CRITICAL and HIGH alerts used to be silently dropped.
    df = make_events(
        failed_rows("A@DOM1", 25)
        + failed_rows("B@DOM1", 12)
        + failed_rows("C@DOM1", 6)
        + failed_rows("D@DOM1", 2)
    )
    alerts = detect_failed_login_alerts(df)
    assert [(a["user"], a["severity"]) for a in alerts] == [
        ("A@DOM1", "CRITICAL"),
        ("B@DOM1", "HIGH"),
        ("C@DOM1", "MEDIUM"),
    ]
    assert alerts[0]["failed_logins"] == 25


def test_failed_login_alerts_none(events):
    assert detect_failed_login_alerts(events) == []


def test_summary_and_report(events):
    summary = dataset_summary(events)
    assert summary["total_events"] == 6
    assert summary["status"] == {"Success": 5, "Fail": 1}
    assert summary["time_range"] == [1, 9]

    features = build_user_features(events)
    features["anomaly_score"] = 0.5
    report = format_report(summary, [], features.head(1), {"precision": 1.0})
    assert "SentinelGraph Security Report" in report
    assert "precision" in report
