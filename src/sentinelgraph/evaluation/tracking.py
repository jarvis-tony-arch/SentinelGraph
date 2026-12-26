"""Optional MLflow tracking of evaluation runs.

MLflow is an optional extra (``pip install -e .[tracking]``). When it is not
installed, or tracking is turned off in the config, nothing is logged and the
run is unaffected: every number is still in the results folder. MLflow's
usage telemetry (and its console hints) are switched off before it is imported.

A tracked run logs:

* params: the evaluation and detector settings, flattened, and the chosen
  ensemble weights;
* metrics: mean PR-AUC, ROC-AUC, R@50 and users caught @50 per method and window;
* tags: the git commit, the package version and the command;
* artefacts: the files the run wrote (metrics.json, comparison.md, ...).
"""

import importlib.util
import os
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from sentinelgraph.config.settings import TrackingConfig
from sentinelgraph.utils.logging_utils import fields, get_logger

logger = get_logger(__name__)

TRACKED_METRICS = ("pr_auc", "roc_auc", "recall_at_50", "users_caught_at_50")


def mlflow_available() -> bool:
    """True when the optional ``mlflow`` package is installed."""
    return importlib.util.find_spec("mlflow") is not None


def flatten(prefix: str, value: Any) -> dict[str, Any]:
    """Nested dicts and lists to ``a.b.c`` keys, as MLflow params need."""
    if isinstance(value, Mapping):
        out: dict[str, Any] = {}
        for k, v in value.items():
            out.update(flatten(f"{prefix}.{k}" if prefix else str(k), v))
        return out
    if isinstance(value, list | tuple) and any(isinstance(v, Mapping) for v in value):
        out = {}
        for i, v in enumerate(value):
            out.update(flatten(f"{prefix}.{i}", v))
        return out
    return {prefix: value}


def run_metrics(results: Mapping[str, Any]) -> dict[str, float]:
    """``<window>.<method>.<metric>`` means from a harness results dict."""
    out: dict[str, float] = {}
    for method, per_split in results["methods"].items():
        for split in ("validate", "test"):
            for metric in TRACKED_METRICS:
                value = per_split[split][metric]["mean"]
                if value is not None and value == value:  # skip None and NaN
                    out[f"{split}.{method}.{metric}"] = float(value)
    return out


def log_run(
    cfg: TrackingConfig,
    run_name: str,
    results: Mapping[str, Any],
    params: Mapping[str, Any],
    artifacts: Mapping[str, Path],
) -> str | None:
    """Log one run to MLflow; return its run id, or ``None`` when not tracked."""
    if not cfg.enabled:
        return None
    if not mlflow_available():
        logger.info("mlflow_not_installed", extra=fields(hint="pip install -e .[tracking]"))
        return None
    os.environ.setdefault("MLFLOW_DISABLE_TELEMETRY", "true")
    os.environ.setdefault("DO_NOT_TRACK", "true")
    os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")
    import mlflow

    mlflow.set_tracking_uri(cfg.uri)
    mlflow.set_experiment(cfg.experiment)
    run_info = results.get("run", {})
    with mlflow.start_run(run_name=run_name) as active:
        mlflow.set_tags(
            {
                "git_commit": run_info.get("git_commit") or "unknown",
                "sentinelgraph_version": run_info.get("sentinelgraph_version", ""),
                "command": run_name,
            }
        )
        flat = {k: str(v)[:500] for k, v in flatten("", params).items()}
        mlflow.log_params(flat)
        mlflow.log_metrics(run_metrics(results))
        for path in artifacts.values():
            if Path(path).is_file():
                mlflow.log_artifact(str(path))
        run_id: str = active.info.run_id
    logger.info("mlflow_run_logged", extra=fields(run_id=run_id, uri=cfg.uri))
    return run_id
