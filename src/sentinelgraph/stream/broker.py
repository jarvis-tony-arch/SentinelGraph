"""Brokers: an in-process queue (tests, CI, benchmarks) and Kafka/Redpanda.

Both offer the same three calls, so the producer and the scorer never know
which one they run on. The Kafka broker needs the optional ``stream`` extra
(``confluent-kafka``); topics are created with one partition, which keeps the
replay in event-time order.
"""

from collections import deque
from importlib import import_module
from typing import Any, Protocol

from sentinelgraph.config.settings import StreamConfig
from sentinelgraph.stream.messages import Message


class Broker(Protocol):
    def send(self, topic: str, message: Message) -> None: ...

    def poll(self, topic: str, timeout: float) -> Message | None: ...

    def flush(self) -> None: ...

    def close(self) -> None: ...


class MemoryBroker:
    """Topics as in-process FIFO queues."""

    def __init__(self) -> None:
        self.topics: dict[str, deque[Message]] = {}

    def send(self, topic: str, message: Message) -> None:
        self.topics.setdefault(topic, deque()).append(message)

    def poll(self, topic: str, timeout: float) -> Message | None:
        queue = self.topics.get(topic)
        return queue.popleft() if queue else None

    def pending(self, topic: str) -> int:
        return len(self.topics.get(topic, ()))

    def flush(self) -> None:
        return None

    def close(self) -> None:
        return None


def _kafka() -> Any:
    try:
        return import_module("confluent_kafka")
    except ImportError as exc:  # pragma: no cover - depends on the extra
        raise RuntimeError(
            "The Kafka broker needs the optional stream extra: "
            "pip install -r requirements-stream.lock (or make setup-stream)"
        ) from exc


class KafkaBroker:
    """Kafka protocol (Redpanda in docker-compose) through confluent-kafka."""

    def __init__(
        self,
        cfg: StreamConfig,
        consume: list[str] | None = None,
        module: Any = None,
        from_start: bool = True,
    ) -> None:
        kafka = module or _kafka()
        self._kafka = kafka
        self._producer = kafka.Producer(
            {
                "bootstrap.servers": cfg.bootstrap_servers,
                "linger.ms": 5,
                "compression.type": "lz4",
                "message.max.bytes": 8_000_000,
            }
        )
        self._consumer = None
        if consume:
            self._consumer = kafka.Consumer(
                {
                    "bootstrap.servers": cfg.bootstrap_servers,
                    "group.id": cfg.group_id,
                    "auto.offset.reset": "earliest" if from_start else "latest",
                    "enable.auto.commit": True,
                    "fetch.message.max.bytes": 8_000_000,
                }
            )
            self._consumer.subscribe(consume)

    def send(self, topic: str, message: Message) -> None:
        headers = list(message.headers.items())
        while True:
            try:
                self._producer.produce(topic, message.value, headers=headers)
                break
            except BufferError:  # local queue full: let it drain
                self._producer.poll(0.1)
        self._producer.poll(0)

    def poll(self, topic: str, timeout: float) -> Message | None:
        if self._consumer is None:
            raise RuntimeError("this broker was not opened for consuming")
        raw = self._consumer.poll(timeout)
        if raw is None:
            return None
        if raw.error():
            if raw.error().code() == self._kafka.KafkaError._PARTITION_EOF:
                return None
            raise RuntimeError(f"Kafka error: {raw.error()}")
        headers = {k: bytes(v) for k, v in (raw.headers() or [])}
        return Message(bytes(raw.value()), headers)

    def flush(self) -> None:
        self._producer.flush()

    def close(self) -> None:
        self._producer.flush()
        if self._consumer is not None:
            self._consumer.close()


def ensure_topics(cfg: StreamConfig, module: Any = None) -> list[str]:
    """Create the event and alert topics (one partition each) if missing."""
    kafka = module or _kafka()
    admin_mod = import_module(f"{kafka.__name__}.admin") if module is None else kafka.admin
    admin = admin_mod.AdminClient({"bootstrap.servers": cfg.bootstrap_servers})
    existing = set(admin.list_topics(timeout=10).topics)
    wanted = [t for t in (cfg.events_topic, cfg.alerts_topic) if t not in existing]
    if wanted:
        futures = admin.create_topics(
            [admin_mod.NewTopic(t, num_partitions=1, replication_factor=1) for t in wanted]
        )
        for future in futures.values():
            future.result(timeout=30)
    return wanted


def make_broker(cfg: StreamConfig, consume: list[str] | None = None) -> Broker:
    if cfg.broker == "kafka":
        return KafkaBroker(cfg, consume)
    return MemoryBroker()
