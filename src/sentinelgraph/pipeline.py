"""End-to-end demo pipeline: load -> rules -> features -> Isolation Forest -> report.

Phase 1 scope: this is the original prototype, now typed, configurable and
tested. Its red-team comparison is an in-sample sanity check, not a held-out
evaluation; the Phase 2-3 stages (chunked ingest, time-split evaluation)
replace it step by step.
"""

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pandas as pd
from sklearn.pipeline import Pipeline

from sentinelgraph.config.settings import Settings
from sentinelgraph.evaluation.metrics import evaluate_detections
from sentinelgraph.evaluation.report import dataset_summary, format_report
from sentinelgraph.features.user_features import build_user_features
from sentinelgraph.ingest.readers import (
    is_machine_account,
    load_auth_events,
    load_redteam_events,
    validate_file,
)
from sentinelgraph.labels.redteam import compromised_users
from sentinelgraph.models.anomaly_detector import save_model, score_users, train_anomaly_detector
from sentinelgraph.models.rules import detect_failed_login_alerts
from sentinelgraph.utils.logging_utils import fields, get_logger

logger = get_logger(__name__)


@dataclass
class PipelineResult:
    summary: dict[str, Any]
    alerts: list[dict[str, Any]]
    scored_users: pd.DataFrame
    evaluation: dict[str, Any] | None
    report: str
    output_files: dict[str, Path] = field(default_factory=dict)

    @property
    def anomalies(self) -> pd.DataFrame:
        return self.scored_users[self.scored_users["is_anomaly"]]


def run_pipeline(settings: Settings, *, evaluate: bool = True, save: bool = True) -> PipelineResult:
    """Run the demo pipeline with the given settings.

    Args:
        settings: Paths, thresholds and model parameters.
        evaluate: Compare against the red-team file if it exists. Labels are
            used only after the model has been trained and scored.
        save: Write results to ``settings.paths.processed_dir``.
    """
    events = load_auth_events(settings.paths.auth_file, nrows=settings.data.nrows)
    summary = dataset_summary(events)

    if not settings.data.include_machine_accounts:
        mask = is_machine_account(events["source_user"])
        logger.info("machine_accounts_excluded", extra=fields(events=int(mask.sum())))
        events = events[~mask]
        if events.empty:
            raise ValueError("No user-account events left after excluding machine accounts.")

    alerts = detect_failed_login_alerts(
        events,
        threshold=settings.rules.failed_login_threshold,
        severity_thresholds=settings.rules.severity_thresholds,
    )
    logger.info("rule_alerts_raised", extra=fields(alerts=len(alerts)))

    user_features = build_user_features(events, settings.features.risk_weights)
    model = train_anomaly_detector(
        user_features,
        features=settings.model.features,
        contamination=settings.model.contamination,
        n_estimators=settings.model.n_estimators,
        random_state=settings.model.random_state,
    )
    scored = score_users(model, user_features, settings.model.features)
    logger.info("users_flagged", extra=fields(users=int(scored["is_anomaly"].sum())))

    evaluation = None
    if evaluate and validate_file(settings.paths.redteam_file):
        redteam = load_redteam_events(settings.paths.redteam_file)
        evaluation = evaluate_detections(
            scored,
            compromised_users(redteam),
            flagged_by_rules={alert["user"] for alert in alerts},
        )

    report = format_report(summary, alerts, scored[scored["is_anomaly"]], evaluation)
    result = PipelineResult(summary, alerts, scored, evaluation, report)

    if save:
        result.output_files = _write_outputs(result, model, settings.paths.processed_dir)
    return result


def _write_outputs(result: PipelineResult, model: Pipeline, output_dir: Path) -> dict[str, Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    files = {
        "user_scores": output_dir / "user_scores.csv",
        "anomalies": output_dir / "anomalies.csv",
        "alerts": output_dir / "alerts.json",
        "summary": output_dir / "summary.json",
        "report": output_dir / "report.txt",
        "model": output_dir / "isolation_forest.joblib",
    }
    result.scored_users.to_csv(files["user_scores"], index=False)
    result.anomalies.to_csv(files["anomalies"], index=False)
    files["alerts"].write_text(json.dumps(result.alerts, indent=2), encoding="utf-8")
    files["summary"].write_text(json.dumps(result.summary, indent=2), encoding="utf-8")
    files["report"].write_text(result.report + "\n", encoding="utf-8")
    save_model(model, files["model"])
    if result.evaluation is not None:
        files["evaluation"] = output_dir / "sanity_check.json"
        files["evaluation"].write_text(json.dumps(result.evaluation, indent=2), encoding="utf-8")
    logger.info("outputs_written", extra=fields(output_dir=output_dir))
    return files
