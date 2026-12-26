"""One-command evaluation: features (built if missing) -> harness -> results files."""

import json
import time
from pathlib import Path
from typing import Any

from sentinelgraph import __version__
from sentinelgraph.config.settings import Settings
from sentinelgraph.evaluation.comparison import write_results
from sentinelgraph.evaluation.harness import evaluate_detectors
from sentinelgraph.features.daily import (
    FEATURES_MANIFEST,
    USER_DAY_FILE,
    feature_settings,
    load_user_day_features,
    write_user_day_features,
)
from sentinelgraph.labels.redteam import load_redteam_parquet, user_day_labels
from sentinelgraph.models.baselines import baseline_detectors
from sentinelgraph.utils.logging_utils import fields, get_logger
from sentinelgraph.utils.run_info import PeakMemory, git_commit

logger = get_logger(__name__)


def _feature_days(settings: Settings) -> tuple[int, int]:
    splits = settings.evaluation.splits
    return splits["fit"][0], splits["test"][1]


def ensure_features(
    settings: Settings, parquet_dir: Path, features_dir: Path, rebuild: bool = False
) -> Path:
    """Return the user-day feature table, building it if missing or stale.

    The table is rebuilt when its day range, population, feature settings or
    feature version differ from the configuration, so changed settings can
    never be evaluated on old features.
    """
    first, last = _feature_days(settings)
    population = settings.evaluation.population
    path = features_dir / USER_DAY_FILE
    manifest_path = features_dir / FEATURES_MANIFEST
    wanted = feature_settings(population, first, last, settings.features)
    if path.is_file() and manifest_path.is_file() and not rebuild:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if all(manifest.get(key) == value for key, value in wanted.items()):
            logger.info("features_reused", extra=fields(path=path))
            return path
        logger.info("features_stale", extra=fields(path=path))
    write_user_day_features(parquet_dir, features_dir, first, last, population, settings.features)
    return path


def run_evaluation(
    settings: Settings,
    parquet_dir: Path,
    features_dir: Path,
    output_dir: Path,
    rebuild_features: bool = False,
) -> tuple[dict[str, Path], dict[str, Any]]:
    """Evaluate every baseline and write metrics.json, comparison.md, pr_curves.png."""
    started = time.perf_counter()
    memory = PeakMemory()
    path = ensure_features(settings, parquet_dir, features_dir, rebuild_features)
    features = load_user_day_features(path)
    labels = user_day_labels(load_redteam_parquet(parquet_dir))
    memory.sample()
    detectors = baseline_detectors(
        settings.model.features, settings.model.contamination, settings.model.n_estimators
    )
    run = evaluate_detectors(features, labels, detectors, settings.evaluation)
    memory.sample()
    run.results["run"] = {
        "features": str(path),
        "runtime_seconds": round(time.perf_counter() - started, 1),
        "peak_rss_mb": memory.peak_mb,
        "sentinelgraph_version": __version__,
        "git_commit": git_commit(),
    }
    paths = write_results(run, output_dir)
    logger.info("evaluation_written", extra=fields(**{k: str(v) for k, v in paths.items()}))
    return paths, run.results
