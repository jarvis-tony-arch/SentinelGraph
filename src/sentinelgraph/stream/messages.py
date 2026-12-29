"""Wire format of the event and alert topics.

An event message carries a batch of events of one day as an Arrow IPC stream,
so a message costs one serialisation however many events it holds. Control
messages (end of a day, end of the replay) are small JSON documents in the
same topic, so they stay in order with the events. Every message has a
``produced_at`` header (wall-clock seconds) for end-to-end latency.
"""

import json
import time
from dataclasses import dataclass, field
from typing import Any

import pandas as pd
import pyarrow as pa

EVENTS = b"E"
CONTROL = b"C"
DAY_END = "day_end"
END = "end"
PRODUCED_AT = "produced_at"


@dataclass
class Message:
    """A broker message: the value and its headers."""

    value: bytes
    headers: dict[str, bytes] = field(default_factory=dict)

    @property
    def produced_at(self) -> float | None:
        raw = self.headers.get(PRODUCED_AT)
        return float(raw) if raw is not None else None


def _stamp() -> dict[str, bytes]:
    return {PRODUCED_AT: repr(time.time()).encode()}


def stamp(message: Message) -> Message:
    """Set ``produced_at`` to now (call it right before sending)."""
    message.headers[PRODUCED_AT] = repr(time.time()).encode()
    return message


def encode_events(batch: pa.RecordBatch) -> Message:
    sink = pa.BufferOutputStream()
    with pa.ipc.new_stream(sink, batch.schema) as writer:
        writer.write_batch(batch)
    return Message(EVENTS + sink.getvalue().to_pybytes(), _stamp())


def encode_control(kind: str, **payload: Any) -> Message:
    return Message(CONTROL + json.dumps({"type": kind, **payload}).encode(), _stamp())


def is_events(message: Message) -> bool:
    return message.value[:1] == EVENTS


def decode_events(message: Message) -> pd.DataFrame:
    with pa.ipc.open_stream(pa.py_buffer(message.value[1:])) as reader:
        frame: pd.DataFrame = reader.read_pandas()
    return frame


def decode_control(message: Message) -> dict[str, Any]:
    if message.value[:1] != CONTROL:
        raise ValueError("not a control message")
    out: dict[str, Any] = json.loads(message.value[1:])
    return out


def encode_alert(alert: dict[str, Any]) -> Message:
    return Message(json.dumps(alert, sort_keys=True).encode(), _stamp())


def decode_alert(message: Message) -> dict[str, Any]:
    out: dict[str, Any] = json.loads(message.value)
    return out
