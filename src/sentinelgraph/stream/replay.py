"""Producer: replay the ingested events in event-time order.

The replay reads each day's Parquet in file order (time order for LANL), cuts
it into messages of ``batch_events`` events and paces them so that event time
runs ``speedup`` times faster than wall time (``speedup=0``: as fast as
possible). After a day's last message it sends a ``day_end`` control message,
and ``end`` after the last day: the scorer closes days on these watermarks.

All events are sent, as a log shipper would; the scorer keeps the population
it scores.
"""

import time
from collections.abc import Iterator, Sequence
from dataclasses import dataclass, field
from pathlib import Path

import pyarrow.dataset as ds

from sentinelgraph.features.daily import READ_COLUMNS
from sentinelgraph.ingest.dataset import auth_dataset
from sentinelgraph.stream.broker import Broker
from sentinelgraph.stream.messages import (
    DAY_END,
    END,
    Message,
    encode_control,
    encode_events,
    stamp,
)
from sentinelgraph.utils.logging_utils import fields, get_logger

logger = get_logger(__name__)

STREAM_COLUMNS = [*READ_COLUMNS, "source_account_type"]


def iter_messages(
    parquet_dir: Path, days: Sequence[int], batch_events: int
) -> Iterator[tuple[int, int | None, int, Message]]:
    """(day, first event time or None for a control message, events, message), in order."""
    dataset = auth_dataset(parquet_dir)
    for day in days:
        for batch in dataset.to_batches(
            columns=STREAM_COLUMNS, filter=ds.field("day") == day, batch_size=batch_events
        ):
            if batch.num_rows:
                first = batch.column("timestamp")[0].as_py()
                yield day, int(first), batch.num_rows, encode_events(batch)
        yield day, None, 0, encode_control(DAY_END, day=day)
    yield days[-1] if days else -1, None, 0, encode_control(END)


@dataclass
class ReplayStats:
    messages: int = 0
    events: int = 0
    seconds: float = 0.0
    behind_seconds_max: float = 0.0  # how far the producer fell behind its schedule
    out_of_order: int = 0
    per_day: dict[int, int] = field(default_factory=dict)

    @property
    def events_per_second(self) -> float:
        return self.events / self.seconds if self.seconds else 0.0


class Pacer:
    """Sleep so that event time advances ``speedup`` times faster than wall time."""

    def __init__(self, speedup: float) -> None:
        self.speedup = speedup
        self._origin: tuple[float, int] | None = None

    def wait(self, event_ts: int) -> float:
        """Sleep until ``event_ts`` is due; return how late it already was (seconds)."""
        if self.speedup <= 0:
            return 0.0
        now = time.perf_counter()
        if self._origin is None:
            self._origin = (now, event_ts)
            return 0.0
        wall0, ts0 = self._origin
        due = wall0 + (event_ts - ts0) / self.speedup
        if due > now:
            time.sleep(due - now)
            return 0.0
        return now - due


def replay(
    broker: Broker,
    topic: str,
    parquet_dir: Path,
    days: Sequence[int],
    batch_events: int,
    speedup: float,
) -> ReplayStats:
    """Send every event of ``days`` to ``topic``, paced, then the watermarks."""
    stats = ReplayStats()
    pacer = Pacer(speedup)
    started = time.perf_counter()
    last_ts = -1
    for day, first_ts, n, message in iter_messages(parquet_dir, days, batch_events):
        if first_ts is not None:
            stats.behind_seconds_max = max(stats.behind_seconds_max, pacer.wait(first_ts))
            if first_ts < last_ts:
                stats.out_of_order += 1
            last_ts = first_ts
            stats.events += n
            stats.per_day[day] = stats.per_day.get(day, 0) + n
        broker.send(topic, stamp(message))
        stats.messages += 1
    broker.flush()
    stats.seconds = time.perf_counter() - started
    logger.info(
        "replay_done",
        extra=fields(
            events=stats.events,
            messages=stats.messages,
            seconds=round(stats.seconds, 1),
            events_per_second=round(stats.events_per_second),
        ),
    )
    return stats
