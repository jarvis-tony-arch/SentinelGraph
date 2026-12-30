"""Consumer and scorer: rolling state, incremental features, alerts.

For every event message the scorer:

1. keeps the population it scores (``evaluation.population``);
2. folds the events into the day's batch accumulator and into the intraday
   per-user state (:mod:`sentinelgraph.stream.state`);
3. scores each new (user, host) edge with the Phase 5 link-anomaly score
   (:mod:`sentinelgraph.stream.graph`);
4. recomputes the features of the users it just saw, scores them with the
   Phase 7 detector (ECOD, fitted on the fit window), and raises an alert the
   first time a user-day's score reaches the threshold.

The threshold is calibrated on the validation window, never on test days: the
score that ``alerts_per_day`` alerts per validation day reach (the batch
detector's daily budget, as a fixed score). On a ``day_end`` watermark the day
is closed exactly as in batch: ``FeatureBuilder.finish_day`` and
``GraphBuilder.add_day`` update the history the next day reads.

Before the first streamed day the state is warmed up on the earlier days from
the Parquet store (the "batch bootstrap"), or loaded from a checkpoint.
"""

import hashlib
import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow.dataset as ds

from sentinelgraph import __version__
from sentinelgraph.config.settings import Settings
from sentinelgraph.explain.reasons import AlertExplainer
from sentinelgraph.features.daily import (
    FEATURE_VERSION,
    READ_COLUMNS,
    DayAccumulator,
    FeatureBuilder,
)
from sentinelgraph.graph.build import GRAPH_VERSION
from sentinelgraph.graph.builder import GraphBuilder
from sentinelgraph.graph.edges import daily_edges
from sentinelgraph.graph.paths import surprise_threshold
from sentinelgraph.ingest.accounts import POLICIES
from sentinelgraph.ingest.chunked import SECONDS_PER_DAY
from sentinelgraph.ingest.dataset import available_days, iter_auth_batches
from sentinelgraph.stream.broker import Broker
from sentinelgraph.stream.checkpoint import Checkpointer, NoCheckpoint
from sentinelgraph.stream.graph import IntradayGraph
from sentinelgraph.stream.messages import (
    DAY_END,
    END,
    Message,
    decode_control,
    decode_events,
    encode_alert,
    is_events,
)
from sentinelgraph.stream.replay import iter_messages
from sentinelgraph.stream.state import IntradayFeatures
from sentinelgraph.utils.logging_utils import fields, get_logger
from sentinelgraph.utils.run_info import PeakMemory

logger = get_logger(__name__)


def stream_days(settings: Settings, parquet_dir: Path) -> list[int]:
    """The days to stream: ``stream.start_day..end_day`` (default: the test window)."""
    ev, cfg = settings.evaluation, settings.stream
    first = ev.splits["test"][0] if cfg.start_day is None else cfg.start_day
    last = ev.splits["test"][1] if cfg.end_day is None else cfg.end_day
    days = [d for d in available_days(parquet_dir) if first <= d <= last]
    if not days:
        raise ValueError(f"No ingested days between {first} and {last}")
    if first <= ev.splits["validate"][1]:
        raise ValueError("streamed days must come after the validation window")
    return days


def fingerprint(settings: Settings, start_day: int) -> str:
    """What a warm state depends on; a checkpoint built otherwise is not reused."""
    ev = settings.evaluation
    data = {
        "feature_version": FEATURE_VERSION,
        "graph_version": GRAPH_VERSION,
        "features": settings.features.model_dump(mode="json", exclude={"risk_weights"}),
        "graph": settings.graph.model_dump(mode="json"),
        "explain": settings.explain.model_dump(mode="json"),
        "splits": {k: list(v) for k, v in ev.splits.items()},
        "population": ev.population,
        "alerts_per_day": settings.stream.alerts_per_day,
        "snapshot_hours": settings.stream.snapshot_hours,
        "batch_events": settings.stream.batch_events,
        "first_stream_day": start_day,
    }
    return hashlib.sha256(json.dumps(data, sort_keys=True).encode()).hexdigest()[:16]


def calibrate(observed: pd.DataFrame, n_cuts: int, budget: int) -> tuple[np.ndarray, float, int]:
    """Per-cut thresholds so that ``budget`` validation user-days alert in all.

    ``observed`` has one row per (user-day, cut) with the highest score the
    user-day reached while that cut's detector was in use (the last cut is the
    full-day score). Each cut's threshold is the same quantile ``q`` of its
    scores; ``q`` is the lowest level at which at most ``budget`` distinct
    user-days reach the threshold of some cut. Returns (thresholds, q, alerts).
    """
    if observed.empty:
        raise ValueError("no validation user-days to calibrate the alert thresholds on")
    wide = observed.pivot_table(index="ud", columns="cut", values="score", aggfunc="max")
    wide = wide.reindex(columns=range(n_cuts))
    values = wide.to_numpy(dtype=float)

    def thresholds(q: float) -> np.ndarray:
        return np.array(
            [
                np.nanquantile(col[~np.isnan(col)], q) if (~np.isnan(col)).any() else np.inf
                for col in values.T
            ]
        )

    def alerts(q: float) -> int:
        with np.errstate(invalid="ignore"):
            return int((values >= thresholds(q)).any(axis=1).sum())

    lo, hi = 0.0, 1.0
    for _ in range(60):
        mid = (lo + hi) / 2
        if alerts(mid) > budget:
            lo = mid
        else:
            hi = mid
    return thresholds(hi), hi, alerts(hi)


@dataclass
class DayResult:
    """What one streamed day produced, for the consistency check."""

    day: int
    stream_rows: pd.DataFrame  # intraday features at the end of the day
    stream_scores: np.ndarray  # full-day detector on those rows
    batch_rows: pd.DataFrame  # FeatureBuilder.finish_day on the same events
    stream_edges: pd.DataFrame  # surprise of each new edge when it first appeared
    batch_edges: pd.DataFrame | None  # GraphBuilder.add_day
    alerts: int
    end_of_day_alerts: int
    events: int


@dataclass
class Metrics:
    messages: int = 0
    events: int = 0
    scored_events: int = 0
    skipped_events: int = 0  # of days closed before a restart (at-least-once delivery)
    process_seconds: list[float] = field(default_factory=list)  # per event message
    message_events: list[int] = field(default_factory=list)
    e2e_seconds: list[float] = field(default_factory=list)  # produced -> scored
    busy_seconds: float = 0.0
    close_seconds: float = 0.0
    checkpoint_seconds: float = 0.0
    checkpoint_bytes: int = 0


class StreamScorer:
    """The scorer's state and its message handler.

    ``models[i]`` scores partial days whose latest event is at or after
    ``cuts[i]`` seconds into the day (the first one also before it);
    ``models[-1]`` is the full-day (batch) detector and ``cuts[-1]`` is 24 h.
    """

    def __init__(
        self,
        settings: Settings,
        features: FeatureBuilder,
        graph: GraphBuilder,
        models: list[AlertExplainer],
        cuts: np.ndarray,
        thresholds: np.ndarray,
        hop_threshold: float,
        last_closed_day: int,
        checkpointer: Checkpointer | None = None,
        fingerprint: str = "",
    ) -> None:
        self.settings = settings
        self.features = features
        self.graph = graph
        self.models = models
        self.cuts = np.asarray(cuts, dtype=np.int64)
        self.thresholds = np.asarray(thresholds, dtype=float)
        self.hop_threshold = hop_threshold
        self.last_closed_day = last_closed_day
        self.checkpointer = checkpointer or NoCheckpoint()
        self.fingerprint = fingerprint
        self.population = set(POLICIES[settings.evaluation.population])
        self.metrics = Metrics()
        self.memory = PeakMemory()
        self.days: list[DayResult] = []
        self.finished = False
        self.keep_days = True  # keep DayResults for the consistency check
        self.tracking = False  # record every score (calibration on validation days)
        self.tracked: list[pd.DataFrame] = []
        self.warm_edges: list[pd.DataFrame] = []  # edge scores of days not kept
        self._day: int | None = None
        self._acc = DayAccumulator()
        self._inc: IntradayFeatures | None = None
        self._graph_day: IntradayGraph | None = None
        self._alerted: set[int] = set()
        self._pending: list[dict[str, Any]] = []
        self._day_alerts = 0
        self._day_events = 0

    @property
    def explainer(self) -> AlertExplainer:
        """The full-day detector: the batch model."""
        return self.models[-1]

    @property
    def score_threshold(self) -> float:
        """The full-day threshold (end-of-day alerts)."""
        return float(self.thresholds[-1])

    # --------------------------------------------------------------- state
    def state(self) -> dict[str, Any]:
        if self._day is not None:
            raise RuntimeError("a checkpoint is taken between days only")
        return {
            "features": self.features,
            "graph": self.graph,
            "models": self.models,
            "cuts": self.cuts,
            "thresholds": self.thresholds,
            "hop_threshold": self.hop_threshold,
            "last_closed_day": self.last_closed_day,
        }

    @classmethod
    def from_state(
        cls,
        settings: Settings,
        state: dict[str, Any],
        checkpointer: Checkpointer | None = None,
        fingerprint: str = "",
    ) -> "StreamScorer":
        return cls(
            settings,
            state["features"],
            state["graph"],
            state["models"],
            state["cuts"],
            state["thresholds"],
            state["hop_threshold"],
            state["last_closed_day"],
            checkpointer,
            fingerprint,
        )

    def save_checkpoint(self) -> None:
        started = time.perf_counter()
        meta = self.checkpointer.save(
            self.state(),
            {
                "fingerprint": self.fingerprint,
                "day": self.last_closed_day,
                "sentinelgraph_version": __version__,
            },
        )
        self.metrics.checkpoint_seconds += time.perf_counter() - started
        self.metrics.checkpoint_bytes = int(meta.get("bytes", 0))

    # ------------------------------------------------------------ messages
    def handle(self, message: Message) -> list[dict[str, Any]]:
        """Process one message; return the alerts it raised."""
        started = time.perf_counter()
        if not is_events(message):
            control = decode_control(message)
            if control["type"] == DAY_END:
                self.close_day(int(control["day"]))
            elif control["type"] == END:
                if self._day is not None:
                    self.close_day(self._day)
                self.finished = True
            out, self._pending = self._pending, []
            return out
        frame = decode_events(message)
        self.metrics.messages += 1
        self.metrics.events += len(frame)
        alerts = self._score(frame)
        took = time.perf_counter() - started
        self.metrics.busy_seconds += took
        self.metrics.process_seconds.append(took)
        self.metrics.message_events.append(len(frame))
        produced = message.produced_at
        if produced is not None:
            self.metrics.e2e_seconds.append(time.time() - produced)
        if self.metrics.messages % 50 == 0:
            self.memory.sample()
        for alert in alerts:
            alert["processing_ms"] = round(took * 1000, 2)
        out, self._pending = [*self._pending, *alerts], []
        return out

    def _open_day(self, day: int) -> None:
        self._day = day
        self._acc = DayAccumulator()
        self._inc = IntradayFeatures(self.features, day)
        self._graph_day = IntradayGraph(self.graph, self.features, day, self.hop_threshold)
        self._alerted = set()
        self._day_alerts = 0
        self._day_events = 0

    def _cut(self, ts: int) -> int:
        second = ts % SECONDS_PER_DAY
        i = int(np.searchsorted(self.cuts[:-1], second, side="right")) - 1
        return max(i, 0)

    def _score(self, frame: pd.DataFrame) -> list[dict[str, Any]]:
        frame = frame[frame["source_account_type"].isin(self.population)]
        if frame.empty:
            return []
        frame = frame.reset_index(drop=True)
        day = int(frame["timestamp"].iloc[0]) // SECONDS_PER_DAY
        if day <= self.last_closed_day:  # re-delivered after a restart: already in the state
            self.metrics.skipped_events += len(frame)
            return []
        if self._day is not None and day != self._day:
            logger.warning("stream_day_without_watermark", extra=fields(day=self._day))
            self.close_day(self._day)
        if self._day is None:
            self._open_day(day)
        assert self._inc is not None and self._graph_day is not None
        self.metrics.scored_events += len(frame)
        self._day_events += len(frame)
        codes = self.features.add_batch(day, frame, self._acc)
        new_keys, first = self._inc.update(codes)
        hop_users = self._graph_day.update(codes, new_keys, first)
        users = np.union1d(np.unique(codes.user), np.asarray(hop_users, dtype=np.int64))
        users = users[[u not in self._alerted for u in users.tolist()]]
        if not len(users):
            return []
        cut = self._cut(int(codes.ts.max()))
        model = self.models[cut]
        rows = self._inc.features(users)
        scores = model.score(rows)
        if self.tracking:
            self.tracked.append(
                pd.DataFrame({"day": day, "user": users, "cut": cut, "score": scores})
            )
        hits = np.flatnonzero(scores >= self.thresholds[cut])
        if not len(hits):
            return []
        last_ts = pd.Series(codes.ts).groupby(codes.user).max()
        contributions = model.contributions(rows.iloc[hits])
        alerts = []
        for j, i in enumerate(hits):
            code = int(users[i])
            self._alerted.add(code)
            ts = int(last_ts.get(code, -1))
            alerts.append(
                self._alert(day, code, rows.iloc[i], float(scores[i]), cut, contributions[j], ts)
            )
        self._day_alerts += len(alerts)
        return alerts

    def _alert(
        self,
        day: int,
        code: int,
        row: pd.Series,
        score: float,
        cut: int,
        contribution: np.ndarray,
        event_ts: int,
        kind: str = "intraday",
    ) -> dict[str, Any]:
        assert self._graph_day is not None
        names = self.explainer.features
        top = np.argsort(-contribution, kind="stable")[:3]
        hops = self._graph_day.hops.get(code, [])
        user = str(row["user"])
        return {
            "alert_id": f"stream-d{day}-{user}",
            "kind": kind,
            "user": user,
            "day": day,
            "event_ts": event_ts,
            "score": round(score, 4),
            "detector_hours": round(float(self.cuts[cut]) / 3600, 2),
            "threshold": round(float(self.thresholds[cut]), 4),
            "events_so_far": int(row["total_events"]),
            "top_features": [{"feature": names[k], "value": float(row[names[k]])} for k in top],
            "anomalous_hops": [
                {"src": h.src, "dst": h.dst, "ts": h.ts, "surprise": round(h.surprise, 3)}
                for h in hops[: self.settings.stream.max_hops_per_alert]
            ],
            "anomalous_hops_total": len(hops),
            "detected_at": time.time(),
        }

    def close_day(self, day: int) -> DayResult | None:
        """Close ``day`` exactly as batch does, raise end-of-day alerts, checkpoint."""
        if self._day is None or day != self._day:
            if day > self.last_closed_day:  # a day without scored events
                self.last_closed_day = day
            return None
        started = time.perf_counter()
        assert self._inc is not None and self._graph_day is not None
        stream_rows = self._inc.features()
        stream_scores = self.explainer.score(stream_rows)
        codes = self.features.users.codes
        user_codes = np.array([codes[u] for u in stream_rows["user"]], dtype=np.int64)
        if self.tracking:
            self.tracked.append(
                pd.DataFrame(
                    {
                        "day": day,
                        "user": user_codes,
                        "cut": len(self.cuts) - 1,
                        "score": stream_scores,
                    }
                )
            )
        # A user-day whose final score reaches the full-day threshold but that
        # never crossed a partial-day threshold is alerted now.
        late: list[int] = [
            int(i)
            for i in np.flatnonzero(stream_scores >= self.score_threshold)
            if int(user_codes[i]) not in self._alerted
        ]
        end_of_day = 0
        if late:
            contributions = self.explainer.contributions(stream_rows.iloc[late])
            end_ts = (day + 1) * SECONDS_PER_DAY - 1
            for j, i in enumerate(late):
                code = int(user_codes[i])
                self._alerted.add(code)
                self._pending.append(
                    self._alert(
                        day,
                        code,
                        stream_rows.iloc[i],
                        float(stream_scores[i]),
                        len(self.cuts) - 1,
                        contributions[j],
                        end_ts,
                        kind="end_of_day",
                    )
                )
            end_of_day = len(late)
        names, hosts = self.features.users.names(), self.features.hosts.names()
        scored = self._graph_day.scored
        stream_edges = pd.DataFrame(
            {
                "day": day,
                "user": [str(names[u]) for u, _, _ in scored],
                "dst": [str(hosts[d]) for _, d, _ in scored],
                "surprise": [s for _, _, s in scored],
            }
        )
        batch_rows = self.features.finish_day(day, self._acc)
        graph_day = self._graph_day.close()
        result = DayResult(
            day=day,
            stream_rows=stream_rows,
            stream_scores=stream_scores,
            batch_rows=batch_rows,
            stream_edges=stream_edges,
            batch_edges=graph_day.edge_scores if graph_day is not None else None,
            alerts=self._day_alerts + end_of_day,
            end_of_day_alerts=end_of_day,
            events=self._day_events,
        )
        if self.keep_days:
            self.days.append(result)
        elif graph_day is not None:
            self.warm_edges.append(graph_day.edge_scores[["day", "user", "dst", "surprise"]])
        self.last_closed_day = day
        self._day = None
        self._inc = None
        self._graph_day = None
        self.memory.sample()
        self.metrics.close_seconds += time.perf_counter() - started
        logger.info(
            "stream_day_closed",
            extra=fields(day=day, events=result.events, alerts=result.alerts),
        )
        self.save_checkpoint()
        return result


# ------------------------------------------------------------------ warm-up
def _fit_day_with_snapshots(
    features: FeatureBuilder,
    parquet_dir: Path,
    day: int,
    cuts: np.ndarray,
    population: str,
    batch_rows: int = 1_000_000,
) -> tuple[list[pd.DataFrame], pd.DataFrame]:
    """Run one day through the builder; features of the users active by each cut."""
    flt = ds.field("source_account_type").isin(list(POLICIES[population]))
    acc = DayAccumulator()
    inc = IntradayFeatures(features, day)
    bounds = day * SECONDS_PER_DAY + cuts
    snaps: list[pd.DataFrame] = []
    taken = 0

    def take_until(ts: int) -> None:
        nonlocal taken
        while taken < len(bounds) and bounds[taken] <= ts:
            snaps.append(inc.features() if len(inc.active) else pd.DataFrame())
            taken += 1

    for batch in iter_auth_batches(parquet_dir, day, READ_COLUMNS, batch_rows, flt):
        ts = batch["timestamp"].to_numpy(dtype=np.int64)
        edges: list[int] = (
            np.searchsorted(ts, bounds[taken:], side="left").tolist() if taken < len(bounds) else []
        )
        start = 0
        for edge in edges:
            if edge > start:
                part = batch.iloc[start:edge].reset_index(drop=True)
                inc.update(features.add_batch(day, part, acc))
                start = edge
            if edge < len(batch):
                take_until(int(ts[edge]))
        if start < len(batch):
            part = batch.iloc[start:].reset_index(drop=True)
            inc.update(features.add_batch(day, part, acc))
    take_until(np.iinfo(np.int64).max)
    return snaps, features.finish_day(day, acc)


def warm_up(
    settings: Settings,
    parquet_dir: Path,
    start_day: int,
    checkpointer: Checkpointer | None = None,
    memory: PeakMemory | None = None,
    live: Checkpointer | None = None,
    resume: bool = False,
) -> tuple[StreamScorer, dict[str, Any]]:
    """A scorer whose state holds every day before ``start_day``.

    ``checkpointer`` is the ``warm`` slot: the state before ``start_day``,
    loaded if its settings match and otherwise built from the Parquet store
    and saved there. The fit days run through the feature builder with
    snapshots at each cut, which fit one detector per cut (the full-day one is
    the batch detector); the later days are replayed through the scorer
    itself, message by message, and the validation days' scores calibrate the
    thresholds. The scorer then saves to ``live`` (the ``latest`` slot) after
    each closed day; with ``resume`` it starts from there when that state
    belongs to the same stream.
    """
    checkpointer = checkpointer or NoCheckpoint()
    key = fingerprint(settings, start_day)
    if resume and live is not None:
        loaded = live.load(key)
        if loaded is not None and int(loaded[0]["last_closed_day"]) >= start_day - 1:
            state, meta = loaded
            logger.info("stream_resumed", extra=fields(day=state["last_closed_day"]))
            return StreamScorer.from_state(settings, state, live, key), {
                "source": "checkpoint (latest)",
                "checkpoint_day": meta.get("day"),
            }
    loaded = checkpointer.load(key)
    if loaded is not None:
        state, meta = loaded
        if int(state["last_closed_day"]) == start_day - 1:
            logger.info("stream_warm_state_loaded", extra=fields(day=start_day - 1))
            return StreamScorer.from_state(settings, state, live, key), {
                "source": "checkpoint (warm)",
                "checkpoint_day": meta.get("day"),
            }
        logger.info("checkpoint_ignored", extra=fields(reason="different day"))
    started = time.perf_counter()
    ev, cfg = settings.evaluation, settings.stream
    first = ev.splits["fit"][0]
    fit_lo, fit_hi = ev.splits["fit"]
    val_lo, val_hi = ev.splits["validate"]
    days = [d for d in available_days(parquet_dir) if first <= d < start_day]
    fit_days = [d for d in days if fit_lo <= d <= fit_hi]
    later = [d for d in days if d > fit_hi]
    if not fit_days:
        raise ValueError(f"No ingested fit days before day {start_day} to warm up on")
    cuts = np.array([round(h * 3600) for h in cfg.snapshot_hours] + [SECONDS_PER_DAY])
    features = FeatureBuilder(settings.features)
    graph = GraphBuilder(settings.graph)
    edge_scores: list[pd.DataFrame] = []
    snapshots: list[list[pd.DataFrame]] = [[] for _ in cuts]
    for day in fit_days:
        snaps, final = _fit_day_with_snapshots(features, parquet_dir, day, cuts[:-1], ev.population)
        for i, snap in enumerate([*snaps, final]):
            snapshots[i].append(snap)
        edges = daily_edges(parquet_dir, day, ev.population)
        if not edges.empty:
            edge_scores.append(graph.add_day(day, edges).edge_scores)
        if memory is not None:
            memory.sample()
        logger.info("stream_warm_fit_day", extra=fields(day=day))
    models = []
    for parts in snapshots:
        rows = pd.concat([p for p in parts if not p.empty], ignore_index=True)
        models.append(AlertExplainer(settings.explain).fit(rows))
    scorer = StreamScorer(
        settings,
        features,
        graph,
        models,
        cuts,
        np.full(len(cuts), np.inf),
        np.inf,
        fit_days[-1],
        NoCheckpoint(),
        key,
    )
    scorer.keep_days = False
    # Validation (and any later warm-up) days: replayed as the stream would see them.
    # (No hop threshold yet: hops do not change which users are scored.)
    val_days = [d for d in later if val_lo <= d <= val_hi]
    for day, _, _, message in iter_messages(parquet_dir, later, cfg.batch_events):
        scorer.tracking = val_lo <= day <= val_hi
        scorer.handle(message)
        if memory is not None and scorer.metrics.messages % 200 == 0:
            memory.sample()
    tracked = pd.concat(scorer.tracked, ignore_index=True) if scorer.tracked else pd.DataFrame()
    if tracked.empty:
        raise ValueError("no validation days before the streamed days to calibrate on")
    tracked["ud"] = tracked["day"].astype(np.int64) * (1 << 32) + tracked["user"].astype(np.int64)
    thresholds, q, val_alerts = calibrate(
        tracked[["ud", "cut", "score"]], len(cuts), cfg.alerts_per_day * len(val_days)
    )
    hop_threshold = surprise_threshold(
        pd.concat(edge_scores + scorer.warm_edges, ignore_index=True),
        first,
        start_day,
        settings.graph.path_edge_quantile,
    )
    scorer = StreamScorer(
        settings,
        features,
        graph,
        models,
        cuts,
        thresholds,
        hop_threshold,
        days[-1],
        checkpointer,
        key,
    )
    seconds = time.perf_counter() - started
    scorer.save_checkpoint()  # the warm slot
    scorer.checkpointer = live or NoCheckpoint()
    logger.info(
        "stream_warmed_up",
        extra=fields(days=len(days), seconds=round(seconds, 1), quantile=round(q, 5)),
    )
    return scorer, {
        "source": "warm-up",
        "days": [days[0], days[-1]],
        "seconds": round(seconds, 1),
        "validation_days": len(val_days),
        "validation_user_days": int(tracked["ud"].nunique()),
        "calibration_quantile": q,
        "validation_alerts": val_alerts,
    }


def consume(
    scorer: StreamScorer,
    broker: Broker,
    events_topic: str,
    alerts_topic: str | None,
    poll_timeout: float,
    idle_timeout: float,
    on_alert: Any = None,
) -> int:
    """Poll ``events_topic`` until the ``end`` watermark (or idle); return alerts sent."""
    sent = 0
    idle_since = time.perf_counter()
    while not scorer.finished:
        message = broker.poll(events_topic, poll_timeout)
        if message is None:
            if time.perf_counter() - idle_since > idle_timeout:
                logger.warning("stream_idle_stop", extra=fields(seconds=idle_timeout))
                break
            continue
        idle_since = time.perf_counter()
        for alert in scorer.handle(message):
            if alerts_topic is not None:
                broker.send(alerts_topic, encode_alert(alert))
            if on_alert is not None:
                on_alert(alert)
            sent += 1
    broker.flush()
    return sent
