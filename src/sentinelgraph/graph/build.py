"""Build and store the graph tables: daily edges, graph features, edge scores."""

import json
import time
from pathlib import Path
from typing import Any

import pandas as pd

from sentinelgraph import __version__
from sentinelgraph.config.settings import GraphConfig
from sentinelgraph.graph.builder import GraphBuilder
from sentinelgraph.graph.edges import daily_edges
from sentinelgraph.ingest.dataset import available_days
from sentinelgraph.utils.logging_utils import fields, get_logger
from sentinelgraph.utils.run_info import PeakMemory, git_commit

logger = get_logger(__name__)

EDGES_FILE = "edges.parquet"
GRAPH_FEATURES_FILE = "graph_user_day.parquet"
EDGE_SCORES_FILE = "edge_scores.parquet"
GRAPH_MANIFEST = "manifest_graph.json"
# Bump when graph definitions change, so stored tables are rebuilt.
GRAPH_VERSION = 1


def graph_settings(
    population: str, first_day: int, last_day: int, cfg: GraphConfig
) -> dict[str, Any]:
    """What stored graph tables were built with; any difference means a rebuild."""
    return {
        "graph_version": GRAPH_VERSION,
        "first_day": first_day,
        "last_day": last_day,
        "population": population,
        "graph_config": cfg.model_dump(mode="json"),
    }


def build_graph_tables(
    parquet_dir: Path,
    first_day: int,
    last_day: int,
    population: str = "users_only",
    cfg: GraphConfig | None = None,
    memory: PeakMemory | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, list[dict[str, Any]]]:
    """Edges, graph features and edge scores for every day in the range."""
    days = [d for d in available_days(parquet_dir) if first_day <= d <= last_day]
    if not days:
        raise ValueError(f"No ingested days between {first_day} and {last_day}")
    builder = GraphBuilder(cfg)
    edges, features, scores, stats = [], [], [], []
    for day in days:
        day_edges = daily_edges(parquet_dir, day, population)
        if day_edges.empty:
            logger.warning("graph_day_empty", extra=fields(day=day))
            continue
        out = builder.add_day(day, day_edges)
        edges.append(day_edges)
        features.append(out.features)
        scores.append(out.edge_scores)
        stats.append(out.stats)
        if memory is not None:
            memory.sample()
    return (
        pd.concat(edges, ignore_index=True),
        pd.concat(features, ignore_index=True),
        pd.concat(scores, ignore_index=True),
        stats,
    )


def write_graph_tables(
    parquet_dir: Path,
    output_dir: Path,
    first_day: int,
    last_day: int,
    population: str = "users_only",
    cfg: GraphConfig | None = None,
) -> tuple[Path, dict[str, Any]]:
    """Build the graph tables and write them with a JSON manifest."""
    cfg = cfg or GraphConfig()
    started = time.perf_counter()
    memory = PeakMemory()
    edges, features, scores, stats = build_graph_tables(
        parquet_dir, first_day, last_day, population, cfg, memory
    )
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    edges.to_parquet(output_dir / EDGES_FILE, index=False)
    features.to_parquet(output_dir / GRAPH_FEATURES_FILE, index=False)
    scores.to_parquet(output_dir / EDGE_SCORES_FILE, index=False)
    manifest: dict[str, Any] = {
        **graph_settings(population, first_day, last_day, cfg),
        "parquet_dir": str(parquet_dir),
        "days": sorted(int(d) for d in features["day"].unique()),
        "edges": len(edges),
        "user_days": len(features),
        "scored_new_edges": len(scores),
        "per_day": stats,
        "runtime_seconds": round(time.perf_counter() - started, 2),
        "peak_rss_mb": memory.peak_mb,
        "sentinelgraph_version": __version__,
        "git_commit": git_commit(),
    }
    (output_dir / GRAPH_MANIFEST).write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8", newline="\n"
    )
    logger.info("graph_written", extra=fields(path=output_dir, user_days=len(features)))
    return output_dir / GRAPH_FEATURES_FILE, manifest


def ensure_graph(
    parquet_dir: Path,
    graph_dir: Path,
    first_day: int,
    last_day: int,
    population: str,
    cfg: GraphConfig,
    rebuild: bool = False,
) -> Path:
    """Return the graph-feature table, building it if missing or stale."""
    path = graph_dir / GRAPH_FEATURES_FILE
    manifest_path = graph_dir / GRAPH_MANIFEST
    wanted = graph_settings(population, first_day, last_day, cfg)
    if path.is_file() and manifest_path.is_file() and not rebuild:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if all(manifest.get(key) == value for key, value in wanted.items()):
            logger.info("graph_reused", extra=fields(path=path))
            return path
        logger.info("graph_stale", extra=fields(path=path))
    write_graph_tables(parquet_dir, graph_dir, first_day, last_day, population, cfg)
    return path
