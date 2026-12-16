"""End-to-end SentinelGraph pipeline and command-line interface.

Usage::

    python -m src.pipeline --sample                 # bundled synthetic data
    python -m src.pipeline --nrows 5000000          # LANL data in data/raw/
    python -m src.pipeline --help
"""

import argparse
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pandas as pd

from src.config import settings
from src.detection.rules import detect_failed_login_alerts
from src.evaluation.metrics import compromised_users, evaluate_detections
from src.features.user_features import build_user_features
from src.models.anomaly_detector import save_model, score_users, train_anomaly_detector
from src.parser.auth_parser import (
    is_machine_account,
    load_auth_events,
    load_redteam_events,
    validate_file,
)
from src.reporting.summary import dataset_summary, format_report
from src.utils.logging_utils import get_logger, setup_logging

logger = get_logger(__name__)


@dataclass
class PipelineConfig:
    auth_file: Path = settings.AUTH_LOG_FILE
    redteam_file: Path | None = settings.REDTEAM_FILE
    output_dir: Path = settings.PROCESSED_DATA_DIR
    nrows: int | None = None
    contamination: float = settings.CONTAMINATION
    failed_login_threshold: int = settings.FAILED_LOGIN_THRESHOLD
    include_machine_accounts: bool = False
    save_outputs: bool = True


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


def run_pipeline(config: PipelineConfig) -> PipelineResult:
    """Load data, detect threats, evaluate, and (optionally) write outputs."""
    events = load_auth_events(config.auth_file, nrows=config.nrows)
    summary = dataset_summary(events)

    if not config.include_machine_accounts:
        mask = is_machine_account(events["source_user"])
        logger.info("Excluding %d events from machine/anonymous accounts", int(mask.sum()))
        events = events[~mask]
        if events.empty:
            raise ValueError("No user-account events left after excluding machine accounts.")

    alerts = detect_failed_login_alerts(events, threshold=config.failed_login_threshold)
    logger.info("Rule engine raised %d alert(s)", len(alerts))

    user_features = build_user_features(events)
    model = train_anomaly_detector(user_features, contamination=config.contamination)
    scored = score_users(model, user_features)
    logger.info("Isolation Forest flagged %d user(s)", int(scored["is_anomaly"].sum()))

    evaluation = None
    if config.redteam_file is not None and validate_file(config.redteam_file):
        redteam = load_redteam_events(config.redteam_file)
        evaluation = evaluate_detections(
            scored,
            compromised_users(redteam),
            flagged_by_rules={alert["user"] for alert in alerts},
        )

    report = format_report(summary, alerts, scored[scored["is_anomaly"]], evaluation)
    result = PipelineResult(summary, alerts, scored, evaluation, report)

    if config.save_outputs:
        result.output_files = _write_outputs(result, model, Path(config.output_dir))
    return result


def _write_outputs(result: PipelineResult, model, output_dir: Path) -> dict[str, Path]:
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
    files["alerts"].write_text(json.dumps(result.alerts, indent=2))
    files["summary"].write_text(json.dumps(result.summary, indent=2))
    files["report"].write_text(result.report + "\n")
    save_model(model, files["model"])
    if result.evaluation is not None:
        files["evaluation"] = output_dir / "evaluation.json"
        files["evaluation"].write_text(json.dumps(result.evaluation, indent=2))
    logger.info("Wrote outputs to %s", output_dir)
    return files


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="sentinelgraph",
        description="Detect suspicious authentication behaviour in LANL-format logs.",
    )
    parser.add_argument(
        "--sample", action="store_true", help="Use the bundled synthetic dataset in data/sample/."
    )
    parser.add_argument(
        "--auth-file", type=Path, help=f"Authentication log (default: {settings.AUTH_LOG_FILE})."
    )
    parser.add_argument(
        "--redteam-file",
        type=Path,
        help=f"Red-team ground truth (default: {settings.REDTEAM_FILE}).",
    )
    parser.add_argument(
        "--no-eval", action="store_true", help="Skip evaluation against red-team ground truth."
    )
    parser.add_argument(
        "--nrows", type=int, default=None, help="Read only the first N authentication events."
    )
    parser.add_argument(
        "--contamination",
        type=float,
        default=settings.CONTAMINATION,
        help="Expected anomaly proportion (default: %(default)s).",
    )
    parser.add_argument(
        "--threshold",
        type=int,
        default=settings.FAILED_LOGIN_THRESHOLD,
        help="Failed logins needed to raise an alert (default: %(default)s).",
    )
    parser.add_argument(
        "--include-machine-accounts",
        action="store_true",
        help="Keep computer ($) and anonymous accounts in the analysis.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=settings.PROCESSED_DATA_DIR,
        help="Where to write results (default: %(default)s).",
    )
    parser.add_argument("--no-save", action="store_true", help="Do not write output files.")
    parser.add_argument("-v", "--verbose", action="store_true", help="Enable debug logging.")
    args = parser.parse_args(argv)

    if not 0 < args.contamination <= 0.5:
        parser.error("--contamination must be in (0, 0.5]")
    if args.nrows is not None and args.nrows <= 0:
        parser.error("--nrows must be positive")
    return args


def config_from_args(args: argparse.Namespace) -> PipelineConfig:
    default_auth = settings.SAMPLE_AUTH_FILE if args.sample else settings.AUTH_LOG_FILE
    default_redteam = settings.SAMPLE_REDTEAM_FILE if args.sample else settings.REDTEAM_FILE
    return PipelineConfig(
        auth_file=args.auth_file or default_auth,
        redteam_file=None if args.no_eval else (args.redteam_file or default_redteam),
        output_dir=args.output_dir,
        nrows=args.nrows,
        contamination=args.contamination,
        failed_login_threshold=args.threshold,
        include_machine_accounts=args.include_machine_accounts,
        save_outputs=not args.no_save,
    )


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    setup_logging(args.verbose)
    config = config_from_args(args)

    if not validate_file(config.auth_file):
        logger.error(
            "Authentication log not found. Download the LANL dataset into %s "
            "(see data/README.md) or run with --sample.",
            settings.RAW_DATA_DIR,
        )
        return 1

    result = run_pipeline(config)
    print(result.report)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
