"""Streaming evaluation: throughput, latency, memory, consistency, time-to-detect.

``run_stream_evaluation`` replays the streamed days through the in-process
broker and the scorer in one loop. ``stream_report`` turns any finished
scorer (in-process or the Kafka consumer) into the report:

* throughput: events per second through the scoring loop;
* latency: processing time per message (p50 / p99, also weighted by events),
  and end-to-end time from production to scoring when it means something
  (a paced replay, or the Kafka path with separate processes);
* memory: peak resident memory, and the checkpoint size;
* consistency: at the end of every day, the streamed features and scores
  against the batch builder on the same events and against the stored batch
  tables (``data/features``, ``data/graph``) when they exist;
* time-to-detect: for each red-team user, from their first red-team event to
  first streaming alert on a red-team user-day, against the batch detector
  (the Phase 7 daily top-k, available once the day is over). Red-team labels
  are read here, for evaluation only.
"""

import json
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from sentinelgraph import __version__
from sentinelgraph.config.settings import Settings
from sentinelgraph.explain.report import daily_alerts
from sentinelgraph.features.daily import FEATURE_COLUMNS, USER_DAY_FILE
from sentinelgraph.graph.build import EDGE_SCORES_FILE
from sentinelgraph.ingest.chunked import SECONDS_PER_DAY
from sentinelgraph.labels.redteam import load_redteam_parquet, user_day_labels
from sentinelgraph.stream.broker import MemoryBroker
from sentinelgraph.stream.checkpoint import make_checkpointer
from sentinelgraph.stream.messages import encode_alert, stamp
from sentinelgraph.stream.replay import Pacer, iter_messages
from sentinelgraph.stream.scorer import DayResult, StreamScorer, stream_days, warm_up
from sentinelgraph.utils.logging_utils import fields, get_logger
from sentinelgraph.utils.run_info import PeakMemory, git_commit

logger = get_logger(__name__)

TOLERANCE = 1e-9


# -------------------------------------------------------------- consistency
def _compare(
    left: pd.DataFrame, right: pd.DataFrame, columns: list[str], keys: list[str]
) -> dict[str, Any]:
    """Row sets and per-column max |difference| of two tables on ``keys``."""
    merged = left.merge(right, on=keys, how="outer", suffixes=("_a", "_b"), indicator=True)
    both = merged[merged["_merge"] == "both"]
    worst: dict[str, float] = {}
    cells_off = 0
    for col in columns:
        a = both[f"{col}_a"].to_numpy(dtype=float)
        b = both[f"{col}_b"].to_numpy(dtype=float)
        diff = np.abs(a - b)
        worst[col] = float(diff.max()) if len(diff) else 0.0
        cells_off += int((diff > TOLERANCE * np.maximum(1.0, np.abs(b))).sum())
    return {
        "rows_a": len(left),
        "rows_b": len(right),
        "rows_matched": len(both),
        "only_a": int((merged["_merge"] == "left_only").sum()),
        "only_b": int((merged["_merge"] == "right_only").sum()),
        "max_abs_diff": max(worst.values()) if worst else 0.0,
        "worst_column": max(worst, key=lambda c: worst[c]) if worst else None,
        "cells_over_tolerance": cells_off,
        "equal": bool(cells_off == 0 and (merged["_merge"] == "both").all()),
    }


def consistency(
    scorer: StreamScorer, features_dir: Path | None, graph_dir: Path | None
) -> dict[str, Any]:
    """Streamed end-of-day values against batch on the same days."""
    days = scorer.days
    if not days:
        return {}
    stream_rows = pd.concat([d.stream_rows for d in days], ignore_index=True)
    stream_rows["score"] = np.concatenate([d.stream_scores for d in days])
    batch_rows = pd.concat([d.batch_rows for d in days], ignore_index=True)
    batch_rows["score"] = scorer.explainer.score(batch_rows)
    cols = [*FEATURE_COLUMNS, "score"]
    out: dict[str, Any] = {
        "same_events": _compare(stream_rows, batch_rows, cols, ["day", "user"]),
    }
    stream_edges = pd.concat([d.stream_edges for d in days], ignore_index=True)
    batch_edges = [d.batch_edges for d in days if d.batch_edges is not None]
    if batch_edges:
        out["edges_same_events"] = _compare(
            stream_edges,
            pd.concat(batch_edges, ignore_index=True),
            ["surprise"],
            ["day", "user", "dst"],
        )
    day_set = [d.day for d in days]
    table = Path(features_dir) / USER_DAY_FILE if features_dir else None
    if table is not None and table.is_file():
        stored = pd.read_parquet(table)
        stored = stored[stored["day"].isin(day_set)].reset_index(drop=True)
        stored["score"] = scorer.explainer.score(stored)
        out["stored_features"] = _compare(stream_rows, stored, cols, ["day", "user"])
        out["stored_features"]["table"] = USER_DAY_FILE
    edge_table = Path(graph_dir) / EDGE_SCORES_FILE if graph_dir else None
    if edge_table is not None and edge_table.is_file():
        stored_edges = pd.read_parquet(edge_table, columns=["day", "user", "dst", "surprise"])
        stored_edges = stored_edges[stored_edges["day"].isin(day_set)]
        out["stored_edges"] = _compare(
            stream_edges, stored_edges, ["surprise"], ["day", "user", "dst"]
        )
        out["stored_edges"]["table"] = EDGE_SCORES_FILE
    return out


# ----------------------------------------------------------- time to detect
def time_to_detect(
    days: list[DayResult], alerts: list[dict[str, Any]], redteam: pd.DataFrame, budget: int
) -> dict[str, Any]:
    """Per red-team user: first red-team event -> first alert on a red-team user-day.

    Only alerts on user-days with red-team activity count. A streaming alert can
    precede the day's first red-team event (a negative delay): the account was
    already flagged that day. The batch detector is the Phase 7 rule: the same
    full-day detector's top ``budget`` user-days of each day, available at the
    end of the day.
    """
    day_set = {d.day for d in days}
    labels = user_day_labels(redteam)
    labels = labels[labels["day"].isin(day_set)]
    if labels.empty:
        return {"users": [], "red_team_users": 0}
    first = labels.groupby("user").agg(
        first_day=("day", "min"), first_ts=("first_redteam_ts", "min")
    )
    stream_alerts = (
        pd.DataFrame(alerts) if alerts else pd.DataFrame(columns=["user", "day", "event_ts"])
    )
    final = pd.concat([d.stream_rows[["day", "user"]] for d in days], ignore_index=True)
    batch_alerts = daily_alerts(final, np.concatenate([d.stream_scores for d in days]), budget)
    positives = set(zip(labels["user"], labels["day"], strict=True))
    on_positive = [(a["user"], a["day"]) in positives for a in alerts]
    stream_hits = stream_alerts[on_positive] if alerts else stream_alerts
    batch_hits = batch_alerts[
        [
            (u, d) in positives
            for u, d in zip(batch_alerts["user"], batch_alerts["day"], strict=True)
        ]
    ]
    rows = []
    for user, info in first.iterrows():
        ts0 = int(info["first_ts"])
        mine = stream_hits[stream_hits["user"] == user]
        stream_ts = int(mine["event_ts"].min()) if len(mine) else None
        b = batch_hits[batch_hits["user"] == user]
        batch_ts = int((b["day"].min() + 1) * SECONDS_PER_DAY) if len(b) else None
        rows.append(
            {
                "user": str(user),
                "first_redteam_day": int(info["first_day"]),
                "first_redteam_ts": ts0,
                "stream_alert_ts": stream_ts,
                "stream_delay_seconds": None if stream_ts is None else stream_ts - ts0,
                "batch_alert_ts": batch_ts,
                "batch_delay_seconds": None if batch_ts is None else batch_ts - ts0,
            }
        )
    table = pd.DataFrame(rows)
    sd = table["stream_delay_seconds"].dropna().to_numpy(dtype=float)
    bd = table["batch_delay_seconds"].dropna().to_numpy(dtype=float)
    on_rt = sum(on_positive)
    return {
        "red_team_users": len(table),
        "detected_stream": len(sd),
        "detected_batch": len(bd),
        "stream_delay_median_seconds": float(np.median(sd)) if len(sd) else None,
        "batch_delay_median_seconds": float(np.median(bd)) if len(bd) else None,
        "alerts_on_red_team_user_days": on_rt,
        "red_team_user_days": len(positives),
        "users": rows,
    }


# ----------------------------------------------------------------- report
def _pct(values: list[float], q: float, weights: list[int] | None = None) -> float | None:
    if not values:
        return None
    v = np.asarray(values, dtype=float)
    if weights is None:
        return float(np.percentile(v, q))
    w = np.asarray(weights, dtype=float)
    order = np.argsort(v)
    cum = np.cumsum(w[order]) / w.sum()
    return float(v[order][np.searchsorted(cum, q / 100)])


def stream_report(
    settings: Settings,
    scorer: StreamScorer,
    alerts: list[dict[str, Any]],
    run: dict[str, Any],
    parquet_dir: Path,
    features_dir: Path | None,
    graph_dir: Path | None,
) -> dict[str, Any]:
    m = scorer.metrics
    wall = run["stream_seconds"]
    proc_ms = [s * 1000 for s in m.process_seconds]
    latency: dict[str, Any] = {
        "messages": m.messages,
        "events_per_message_mean": round(float(np.mean(m.message_events)), 1) if m.messages else 0,
        "processing_ms_p50": _pct(proc_ms, 50),
        "processing_ms_p99": _pct(proc_ms, 99),
        "processing_ms_p50_by_event": _pct(proc_ms, 50, m.message_events),
        "processing_ms_p99_by_event": _pct(proc_ms, 99, m.message_events),
    }
    if run.get("end_to_end_meaningful") and m.e2e_seconds:
        e2e = [s * 1000 for s in m.e2e_seconds]
        latency["end_to_end_ms_p50"] = _pct(e2e, 50)
        latency["end_to_end_ms_p99"] = _pct(e2e, 99)
    try:
        redteam = load_redteam_parquet(parquet_dir)
        ttd = time_to_detect(scorer.days, alerts, redteam, settings.stream.alerts_per_day)
    except FileNotFoundError:
        ttd = {"note": "no red-team labels ingested"}
    per_day = [
        {
            "day": d.day,
            "events": d.events,
            "alerts": d.alerts,
            "end_of_day_alerts": d.end_of_day_alerts,
            "user_days": len(d.stream_rows),
        }
        for d in scorer.days
    ]
    return {
        "run": {
            **run,
            "score_threshold": scorer.score_threshold,
            "detector_hours": [round(float(c) / 3600, 2) for c in scorer.cuts],
            "thresholds": [round(float(t), 4) for t in scorer.thresholds],
            "hop_threshold": scorer.hop_threshold,
            "population": settings.evaluation.population,
            "sentinelgraph_version": __version__,
            "git_commit": git_commit(),
        },
        "throughput": {
            "events": m.events,
            "scored_events": m.scored_events,
            "stream_seconds": round(wall, 2),
            "events_per_second": round(m.events / wall) if wall else None,
            "scored_events_per_second": round(m.scored_events / wall) if wall else None,
            "busy_seconds": round(m.busy_seconds, 2),
            "day_close_seconds": round(m.close_seconds, 2),
            "checkpoint_seconds": round(m.checkpoint_seconds, 2),
        },
        "latency": latency,
        "memory": {
            "peak_rss_mb": max(scorer.memory.peak_mb, run.get("peak_rss_mb", 0)),
            "checkpoint_mb": round(m.checkpoint_bytes / 2**20, 1),
        },
        "alerts": {"total": len(alerts), "per_day": per_day},
        "consistency": consistency(scorer, features_dir, graph_dir),
        "time_to_detect": ttd,
    }


def _ms(x: float | None) -> str:
    return "n/a" if x is None else f"{x:,.1f} ms"


def _dur(seconds: float | None) -> str:
    if seconds is None:
        return "not detected"
    sign = "-" if seconds < 0 else ""
    s = abs(int(seconds))
    return f"{sign}{s // 3600}h {s % 3600 // 60:02d}m {s % 60:02d}s"


def _check_line(name: str, c: dict[str, Any]) -> str:
    verdict = "equal" if c["equal"] else "**differs**"
    return (
        f"| {name} | {c['rows_matched']:,} of {c['rows_b']:,} | {c['only_a']:,} / {c['only_b']:,} "
        f"| {c['max_abs_diff']:.3g} | {c['cells_over_tolerance']:,} | {verdict} |"
    )


def render_report(r: dict[str, Any]) -> str:
    run, t, lat, mem = r["run"], r["throughput"], r["latency"], r["memory"]
    lines = [
        "# Streaming detection: evaluation",
        "",
        f"Broker **{run['broker']}**, days {run['days'][0]}-{run['days'][-1]}, "
        + (
            f"{run['batch_events']:,} events per message, speed-up "
            + ("as fast as possible" if not run["speedup"] else f"{run['speedup']:g}x")
            if run["batch_events"]
            else f"{lat['events_per_message_mean']:,.0f} events per message on average (message "
            "size and speed-up are set by the producer)"
        )
        + f". Generated by `{run['command']}`.",
        "",
        f"State warm-up: {run['warm_up']['source']}"
        + (
            f" (days {run['warm_up']['days'][0]}-{run['warm_up']['days'][1]}, "
            f"{run['warm_up']['seconds']:.0f} s)"
            if run["warm_up"]["source"] == "warm-up"
            else ""
        )
        + ". Detectors for partial days cut at "
        + ", ".join(f"{h:g}" for h in run["detector_hours"][:-1])
        + " h, and the full-day (batch) detector; their thresholds were calibrated together "
        f"on the validation days for {run['alerts_per_day']} alerted user-days per day "
        f"(full-day threshold {run['score_threshold']:.4g}). Anomalous-hop surprise "
        f"threshold {run['hop_threshold']:.4g}.",
        "",
        "## Throughput, latency, memory",
        "",
        "| | |",
        "| --- | --- |",
        f"| Events | {t['events']:,} ({t['scored_events']:,} in the scored population) |",
        f"| Streaming time | {t['stream_seconds']:,.1f} s |",
        f"| Throughput | {t['events_per_second'] or 0:,} events/s"
        + (" (bounded by the replay pace)" if run.get("paced") else "")
        + " |",
        f"| Processing per message, p50 / p99 | {_ms(lat['processing_ms_p50'])} / "
        f"{_ms(lat['processing_ms_p99'])} |",
        f"| The same, weighted by events | {_ms(lat['processing_ms_p50_by_event'])} / "
        f"{_ms(lat['processing_ms_p99_by_event'])} |",
    ]
    if "end_to_end_ms_p50" in lat:
        lines.append(
            f"| End to end (produced to scored), p50 / p99 | {_ms(lat['end_to_end_ms_p50'])} / "
            f"{_ms(lat['end_to_end_ms_p99'])} |"
        )
    lines += [
        f"| Closing the days (batch steps) | {t['day_close_seconds']:,.1f} s |",
        f"| Checkpoints | {t['checkpoint_seconds']:,.1f} s, {mem['checkpoint_mb']:,} MB each |",
        f"| Peak memory | {mem['peak_rss_mb']:,} MB |",
        "",
        "## Consistency with batch",
        "",
        "Every streamed user-day at the end of its day against batch. Tolerance "
        f"{TOLERANCE:g} relative.",
        "",
        "| Check | Rows matched | Only stream / only batch | Max abs diff | Cells over | Verdict |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    names = {
        "same_events": "Features + score vs the batch builder, same events",
        "edges_same_events": "New-edge surprise vs the batch graph step, same events",
        "stored_features": "Features + score vs the stored batch table",
        "stored_edges": "New-edge surprise vs the stored edge scores",
    }
    for key, label in names.items():
        if key in r["consistency"]:
            lines.append(_check_line(label, r["consistency"][key]))
    ttd = r["time_to_detect"]
    lines += ["", "## Time to detect (red-team labels, evaluation only)", ""]
    if ttd.get("users"):
        lines += [
            f"{ttd['red_team_users']} red-team users active on the streamed days. Streaming "
            f"detects {ttd['detected_stream']}, batch {ttd['detected_batch']} (the Phase 7 rule: "
            f"the full-day detector's top {run['alerts_per_day']} user-days per day, available "
            "at the end of the day). Only alerts on red-team user-days count. Median delay from "
            "the first red-team event: streaming "
            f"{_dur(ttd['stream_delay_median_seconds'])}, batch "
            f"{_dur(ttd['batch_delay_median_seconds'])}. "
            f"{ttd['alerts_on_red_team_user_days']} of {r['alerts']['total']:,} streaming alerts "
            f"are on red-team user-days ({ttd['red_team_user_days']} such user-days).",
            "",
            "| User | First red-team event | Streaming delay | Batch delay |",
            "| --- | --- | --- | --- |",
        ]
        for u in ttd["users"]:
            day, sec = divmod(u["first_redteam_ts"], SECONDS_PER_DAY)
            lines.append(
                f"| {u['user']} | d{day} {sec // 3600:02d}:{sec % 3600 // 60:02d} | "
                f"{_dur(u['stream_delay_seconds'])} | {_dur(u['batch_delay_seconds'])} |"
            )
        lines += [
            "",
            "Delays are in event time; at a speed-up of S the wall-clock delay is the event-time "
            "delay / S plus the processing latency.",
        ]
    else:
        lines.append("No red-team user is active on the streamed days.")
    lines += [
        "",
        "## Alerts per day",
        "",
        "| Day | Events scored | User-days | Alerts | Of which at the end of the day |",
        "| --- | --- | --- | --- | --- |",
    ]
    for d in r["alerts"]["per_day"]:
        lines.append(
            f"| {d['day']} | {d['events']:,} | {d['user_days']:,} | {d['alerts']} "
            f"| {d['end_of_day_alerts']} |"
        )
    lines += [
        "",
        f"Run: {run.get('total_seconds', 0):,.1f} s in all, "
        f"version {run['sentinelgraph_version']}, commit {run['git_commit']}.",
        "",
    ]
    return "\n".join(lines)


def write_report(report: dict[str, Any], alerts: list[dict[str, Any]], output_dir: Path) -> Path:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "stream_eval.json").write_text(
        json.dumps(report, indent=2, default=str) + "\n", encoding="utf-8", newline="\n"
    )
    with (output_dir / "alerts.jsonl").open("w", encoding="utf-8", newline="\n") as fh:
        for a in alerts:
            fh.write(json.dumps(a, sort_keys=True) + "\n")
    path = output_dir / "stream_eval.md"
    path.write_text(render_report(report), encoding="utf-8", newline="\n")
    logger.info("stream_report_written", extra=fields(path=path))
    return path


# -------------------------------------------------------------------- run
def run_stream_evaluation(
    settings: Settings,
    parquet_dir: Path,
    features_dir: Path | None,
    graph_dir: Path | None,
    output_dir: Path,
    speedup: float = 0.0,
    command: str = "sentinelgraph stream-evaluate",
    progress: Callable[[int], None] | None = None,
) -> dict[str, Any]:
    """Replay the streamed days through the in-process broker; write the report."""
    started = time.perf_counter()
    memory = PeakMemory()
    cfg = settings.stream
    days = stream_days(settings, parquet_dir)
    scorer, warm = warm_up(
        settings,
        parquet_dir,
        days[0],
        make_checkpointer(cfg, "warm"),
        memory,
        live=make_checkpointer(cfg, "evaluate"),
    )
    broker = MemoryBroker()
    pacer = Pacer(speedup)
    alerts: list[dict[str, Any]] = []
    loop_started = time.perf_counter()
    for day, first_ts, _, message in iter_messages(parquet_dir, days, cfg.batch_events):
        if first_ts is not None:
            pacer.wait(first_ts)
        broker.send(cfg.events_topic, stamp(message))
        polled = broker.poll(cfg.events_topic, 0)
        assert polled is not None
        for alert in scorer.handle(polled):
            broker.send(cfg.alerts_topic, encode_alert(alert))
            broker.poll(cfg.alerts_topic, 0)
            alerts.append(alert)
        if first_ts is None and progress is not None:
            progress(day)
    stream_seconds = time.perf_counter() - loop_started
    memory.sample()
    run = {
        "broker": "memory",
        "command": command,
        "days": days,
        "batch_events": cfg.batch_events,
        "speedup": speedup,
        "alerts_per_day": cfg.alerts_per_day,
        "warm_up": warm,
        "stream_seconds": stream_seconds,
        "end_to_end_meaningful": speedup > 0,
        "paced": speedup > 0,
        "peak_rss_mb": memory.peak_mb,
    }
    report = stream_report(settings, scorer, alerts, run, parquet_dir, features_dir, graph_dir)
    report["run"]["total_seconds"] = round(time.perf_counter() - started, 1)
    write_report(report, alerts, output_dir)
    return report
