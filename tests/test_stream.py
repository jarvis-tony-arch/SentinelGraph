"""Phase 10: streaming detection (in-process broker; Kafka and Redis faked)."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pytest
from typer.testing import CliRunner

from sentinelgraph.cli import SYNTHETIC_SPLITS, app
from sentinelgraph.config.settings import (
    SYNTHETIC_AUTH_FILE,
    SYNTHETIC_REDTEAM_FILE,
    Settings,
    StreamConfig,
)
from sentinelgraph.features.daily import DayAccumulator, FeatureBuilder, feed_days
from sentinelgraph.ingest.chunked import ingest_auth, ingest_redteam
from sentinelgraph.stream import broker as broker_mod
from sentinelgraph.stream.broker import KafkaBroker, MemoryBroker, ensure_topics, make_broker
from sentinelgraph.stream.checkpoint import (
    FileCheckpoint,
    NoCheckpoint,
    RedisCheckpoint,
    make_checkpointer,
)
from sentinelgraph.stream.evaluate import _compare, run_stream_evaluation
from sentinelgraph.stream.messages import (
    DAY_END,
    END,
    PRODUCED_AT,
    Message,
    decode_alert,
    decode_control,
    decode_events,
    encode_alert,
    encode_control,
    encode_events,
    is_events,
    stamp,
)
from sentinelgraph.stream.replay import Pacer, iter_messages, replay
from sentinelgraph.stream.scorer import calibrate, consume, fingerprint, stream_days, warm_up
from sentinelgraph.stream.state import IntradayFeatures

runner = CliRunner()


@pytest.fixture(scope="module")
def parquet(tmp_path_factory):
    out = tmp_path_factory.mktemp("stream") / "parquet"
    settings = Settings()
    ingest_auth(SYNTHETIC_AUTH_FILE, out, settings.ingest, settings.accounts)
    ingest_redteam(SYNTHETIC_REDTEAM_FILE, out, settings.accounts)
    return out


def _settings(tmp_path: Path, **stream) -> Settings:
    settings = Settings()
    settings.evaluation.splits = dict(SYNTHETIC_SPLITS)
    settings.stream.checkpoint_dir = tmp_path / "checkpoint"
    settings.stream.batch_events = 500
    for key, value in stream.items():
        setattr(settings.stream, key, value)
    return settings


# ----------------------------------------------------------------- messages
def test_messages_round_trip():
    frame = pd.DataFrame({"timestamp": [1, 2], "src_user": ["U1@DOM1", "U2@DOM1"]})
    message = encode_events(pa.RecordBatch.from_pandas(frame, preserve_index=False))
    assert is_events(message)
    assert message.produced_at is not None
    pd.testing.assert_frame_equal(decode_events(message), frame)
    control = encode_control(DAY_END, day=3)
    assert not is_events(control)
    assert decode_control(control) == {"type": DAY_END, "day": 3}
    with pytest.raises(ValueError, match="not a control"):
        decode_control(message)
    alert = {"user": "U1@DOM1", "score": 1.5}
    assert decode_alert(encode_alert(alert)) == alert
    old = Message(b"C{}", {PRODUCED_AT: b"1.0"})
    assert stamp(old).produced_at > 1.0
    assert Message(b"C{}").produced_at is None


def test_memory_broker_is_fifo_per_topic():
    broker = MemoryBroker()
    broker.send("a", Message(b"1"))
    broker.send("a", Message(b"2"))
    broker.send("b", Message(b"3"))
    assert broker.pending("a") == 2
    assert broker.poll("a", 0).value == b"1"
    assert broker.poll("a", 0).value == b"2"
    assert broker.poll("a", 0) is None
    assert broker.poll("b", 0).value == b"3"
    broker.flush()
    broker.close()
    assert isinstance(make_broker(StreamConfig()), MemoryBroker)


# ------------------------------------------------------------------ fake kafka
class _Err:
    def __init__(self, code):
        self._code = code

    def code(self):
        return self._code

    def __str__(self):
        return f"error {self._code}"


class _Raw:
    def __init__(self, value, headers=None, error=None):
        self._value, self._headers, self._error = value, headers, error

    def value(self):
        return self._value

    def headers(self):
        return self._headers

    def error(self):
        return self._error


class _FakeKafka:
    __name__ = "fake_kafka"

    class KafkaError:
        _PARTITION_EOF = -191

    def __init__(self):
        self.log = []
        self.queue = []
        self.full_once = True
        kafka = self

        class Producer:
            def __init__(self, conf):
                kafka.log.append(("producer", conf))

            def produce(self, topic, value, headers=None):
                if kafka.full_once:
                    kafka.full_once = False
                    raise BufferError
                kafka.queue.append(_Raw(value, headers))

            def poll(self, timeout):
                return 0

            def flush(self):
                kafka.log.append(("flush",))

        class Consumer:
            def __init__(self, conf):
                kafka.log.append(("consumer", conf))

            def subscribe(self, topics):
                kafka.log.append(("subscribe", topics))

            def poll(self, timeout):
                return kafka.queue.pop(0) if kafka.queue else None

            def close(self):
                kafka.log.append(("close",))

        class NewTopic:
            def __init__(self, name, num_partitions, replication_factor):
                self.name = name

        class _Future:
            def result(self, timeout):
                return None

        class AdminClient:
            def __init__(self, conf):
                pass

            def list_topics(self, timeout):
                return type("Meta", (), {"topics": {"auth-events": None}})()

            def create_topics(self, topics):
                kafka.log.append(("create", [t.name for t in topics]))
                return {t.name: _Future() for t in topics}

        self.Producer, self.Consumer = Producer, Consumer
        self.admin = type("admin", (), {"AdminClient": AdminClient, "NewTopic": NewTopic})


def test_kafka_broker_with_a_fake_client():
    kafka = _FakeKafka()
    cfg = StreamConfig()
    producer_only = KafkaBroker(cfg, module=kafka)
    with pytest.raises(RuntimeError, match="not opened for consuming"):
        producer_only.poll("auth-events", 0)
    broker = KafkaBroker(cfg, consume=["auth-events"], module=kafka)
    broker.send("auth-events", Message(b"E1", {PRODUCED_AT: b"2.5"}))  # retries a full queue
    got = broker.poll("auth-events", 0)
    assert got.value == b"E1" and got.produced_at == 2.5
    assert broker.poll("auth-events", 0) is None
    kafka.queue.append(_Raw(None, error=_Err(kafka.KafkaError._PARTITION_EOF)))
    assert broker.poll("auth-events", 0) is None
    kafka.queue.append(_Raw(None, error=_Err(7)))
    with pytest.raises(RuntimeError, match="Kafka error"):
        broker.poll("auth-events", 0)
    broker.close()
    assert ("subscribe", ["auth-events"]) in kafka.log and ("close",) in kafka.log
    assert ensure_topics(cfg, module=kafka) == ["alerts"]


def test_kafka_needs_the_extra(monkeypatch):
    def missing(name):
        raise ImportError(name)

    monkeypatch.setattr(broker_mod, "import_module", missing)
    with pytest.raises(RuntimeError, match="stream extra"):
        broker_mod._kafka()


# ------------------------------------------------------------------- replay
def test_pacer_waits_for_event_time(monkeypatch):
    now = [100.0]
    slept = []
    monkeypatch.setattr("sentinelgraph.stream.replay.time.perf_counter", lambda: now[0])

    def sleep(seconds):
        slept.append(seconds)
        now[0] += seconds

    monkeypatch.setattr("sentinelgraph.stream.replay.time.sleep", sleep)
    pacer = Pacer(1000.0)
    assert pacer.wait(5_000) == 0.0  # first event: the clock starts
    assert pacer.wait(6_000) == 0.0
    assert slept == [pytest.approx(1.0)]
    now[0] += 3.0  # the producer fell behind
    assert pacer.wait(7_000) == pytest.approx(2.0)
    assert Pacer(0).wait(10**9) == 0.0


def test_replay_is_event_time_ordered_with_watermarks(parquet):
    broker = MemoryBroker()
    stats = replay(broker, "t", parquet, [1, 2], 700, 0.0)
    kinds, last = [], -1
    while (m := broker.poll("t", 0)) is not None:
        if is_events(m):
            ts = decode_events(m)["timestamp"].to_numpy()
            assert (np.diff(ts) >= 0).all() and ts[0] >= last
            last = int(ts[-1])
            kinds.append("E")
        else:
            kinds.append(decode_control(m)["type"])
    assert kinds.count(DAY_END) == 2 and kinds[-1] == END
    assert stats.out_of_order == 0 and stats.events > 0
    assert stats.events_per_second > 0
    days = [d for d, _, _, _ in iter_messages(parquet, [2], 10_000)]
    assert set(days) == {2}


# ------------------------------------------------------------- consistency
def test_intraday_features_equal_batch_at_every_step(parquet):
    settings = Settings()
    builder = FeatureBuilder(settings.features)
    feed_days(builder, parquet, [0, 1], "users_only", 1_000_000, None)
    acc = DayAccumulator()
    inc = IntradayFeatures(builder, 2)
    for _, _, _, message in iter_messages(parquet, [2], 1_000):
        if not is_events(message):
            continue
        frame = decode_events(message)
        frame = frame[frame["source_account_type"] == "user"].reset_index(drop=True)
        if frame.empty:
            continue
        codes = builder.add_batch(2, frame, acc)
        inc.update(codes)
        some = np.unique(codes.user)[:5]
        part = inc.features(some).drop(columns="destination_entropy").reset_index(drop=True)
        full = inc.features().drop(columns="destination_entropy")
        full = full.set_index("user").loc[part["user"]].reset_index()
        pd.testing.assert_frame_equal(part[full.columns], full, check_exact=False, rtol=1e-12)
    stream = inc.features()
    batch = builder.finish_day(2, acc)
    result = _compare(stream, batch, list(batch.columns.drop(["day", "user"])), ["day", "user"])
    assert result["equal"] and result["max_abs_diff"] == 0, result


def test_calibrate_spends_the_budget_across_cuts():
    rng = np.random.default_rng(0)
    rows = []
    for ud in range(200):
        for cut in range(3):
            rows.append({"ud": ud, "cut": cut, "score": rng.normal() + cut})
    observed = pd.DataFrame(rows)
    thresholds, q, alerts = calibrate(observed, 3, 20)
    assert alerts <= 20 and 0 < q <= 1
    assert len(thresholds) == 3 and np.all(np.diff(thresholds) > 0)
    assert calibrate(observed, 3, 1000)[2] > 20
    with pytest.raises(ValueError, match="no validation"):
        calibrate(observed.iloc[:0], 3, 5)


def test_stream_evaluation_matches_batch(parquet, tmp_path):
    settings = _settings(tmp_path)
    report = run_stream_evaluation(settings, parquet, None, None, tmp_path / "out")
    consistency = report["consistency"]
    assert consistency["same_events"]["equal"]
    assert consistency["same_events"]["rows_matched"] > 0
    assert consistency["edges_same_events"]["equal"]
    assert report["throughput"]["events"] > report["throughput"]["scored_events"] > 0
    assert report["latency"]["processing_ms_p99"] >= report["latency"]["processing_ms_p50"] > 0
    assert report["memory"]["peak_rss_mb"] > 0
    ttd = report["time_to_detect"]
    assert ttd["red_team_users"] == 2
    # Every alert is on a streamed day, at most one per user-day, at or above its cut's threshold.
    lines = (tmp_path / "out" / "alerts.jsonl").read_text().splitlines()
    alerts = [json.loads(line) for line in lines]
    assert alerts and {a["day"] for a in alerts} == {2}
    assert len({(a["user"], a["day"]) for a in alerts}) == len(alerts)
    assert all(a["score"] >= a["threshold"] for a in alerts)
    assert len(alerts) == report["alerts"]["total"]
    text = (tmp_path / "out" / "stream_eval.md").read_text()
    assert "equal" in text and "Time to detect" in text
    assert (tmp_path / "checkpoint" / "warm.pkl").is_file()
    assert (tmp_path / "checkpoint" / "evaluate.pkl").is_file()
    assert not (tmp_path / "checkpoint" / "latest.pkl").exists()  # the live scorer's slot


def test_warm_state_and_resume_from_checkpoints(parquet, tmp_path):
    settings = _settings(tmp_path)
    warm = FileCheckpoint(settings.stream.checkpoint_dir, "warm")
    live = FileCheckpoint(settings.stream.checkpoint_dir, "latest")
    first, info = warm_up(settings, parquet, 2, warm, live=live)
    assert info["source"] == "warm-up" and first.last_closed_day == 1
    second, info2 = warm_up(settings, parquet, 2, warm, live=live, resume=True)
    assert info2["source"] == "checkpoint (warm)"  # nothing streamed yet
    assert np.array_equal(first.thresholds, second.thresholds)
    # Stream day 2, then "restart": the scorer resumes after day 2 and skips
    # the re-delivered events of the day it already closed.
    broker = MemoryBroker()
    replay(broker, "events", parquet, [2], 500, 0.0)
    consume(second, broker, "events", None, 0.0, 5.0)
    assert live.load(second.fingerprint)[1]["day"] == 2
    third, info3 = warm_up(settings, parquet, 2, warm, live=live, resume=True)
    assert info3 == {"source": "checkpoint (latest)", "checkpoint_day": 2}
    replay(broker, "events", parquet, [2], 500, 0.0)
    assert consume(third, broker, "events", None, 0.0, 5.0) == 0
    assert third.metrics.skipped_events == second.metrics.scored_events
    assert third.metrics.scored_events == 0
    # Without resume (an evaluation) the warm state is used again.
    _, info4 = warm_up(settings, parquet, 2, warm, live=live)
    assert info4["source"] == "checkpoint (warm)"
    other = _settings(tmp_path, alerts_per_day=7)
    assert fingerprint(other, 2) != fingerprint(settings, 2)
    _, info5 = warm_up(other, parquet, 2, warm, live=live, resume=True)  # settings differ
    assert info5["source"] == "warm-up"


def test_kafka_style_consume_loop(parquet, tmp_path):
    settings = _settings(tmp_path, checkpoint="none")
    scorer, _ = warm_up(settings, parquet, 2, make_checkpointer(settings.stream))
    broker = MemoryBroker()
    replay(broker, "events", parquet, [2], 500, 0.0)
    seen = []
    sent = consume(scorer, broker, "events", "alerts", 0.0, 5.0, on_alert=seen.append)
    assert scorer.finished and sent == len(seen) == broker.pending("alerts")
    assert scorer.last_closed_day == 2


def test_stream_days_rejects_leaky_windows(parquet, tmp_path):
    settings = _settings(tmp_path)
    assert stream_days(settings, parquet) == [2]
    settings.stream.start_day = 1
    with pytest.raises(ValueError, match="after the validation"):
        stream_days(settings, parquet)


# -------------------------------------------------------------- checkpoints
class _FakeRedis:
    def __init__(self):
        self.store = {}

    def pipeline(self):
        return self

    def set(self, key, value):
        self.store[key] = value if isinstance(value, bytes) else value.encode()

    def execute(self):
        return None

    def get(self, key):
        return self.store.get(key)


def test_file_and_redis_checkpoints(tmp_path, monkeypatch):
    state = {"a": np.arange(5), "b": "x"}
    for store in (FileCheckpoint(tmp_path / "c"), RedisCheckpoint("", "p", client=_FakeRedis())):
        assert store.load("k") is None
        meta = store.save(state, {"fingerprint": "k", "day": 4})
        assert meta["bytes"] > 0
        loaded, got = store.load("k")
        assert np.array_equal(loaded["a"], state["a"]) and got["day"] == 4
        assert store.load("other") is None
    fake = _FakeRedis()
    redis_store = RedisCheckpoint("", "p", client=fake)
    monkeypatch.setattr("sentinelgraph.stream.checkpoint.CHUNK_BYTES", 16)
    redis_store.save(state, {"fingerprint": "k"})
    assert json.loads(fake.store["p:meta"])["chunks"] > 1
    assert redis_store.load("k")[0]["b"] == "x"
    fake.store["p:0"] = b"tampered" + fake.store["p:0"]
    with pytest.raises(ValueError, match="corrupt"):
        redis_store.load("k")
    del fake.store["p:1"]
    with pytest.raises(ValueError, match="incomplete"):
        redis_store.load("k")
    assert NoCheckpoint().load("k") is None
    assert NoCheckpoint().save(state, {}).get("bytes", 0) == 0
    assert isinstance(make_checkpointer(StreamConfig(checkpoint="none")), NoCheckpoint)
    assert isinstance(make_checkpointer(StreamConfig(checkpoint="file")), FileCheckpoint)
    with pytest.raises(ValueError, match="slot"):
        make_checkpointer(StreamConfig(), "other")


def test_stream_config_validation():
    with pytest.raises(ValueError, match="snapshot_hours"):
        StreamConfig(snapshot_hours=[2.0, 1.0])
    with pytest.raises(ValueError, match="snapshot_hours"):
        StreamConfig(snapshot_hours=[25.0])


# ---------------------------------------------------------------------- CLI
def test_cli_stream_evaluate_synthetic(tmp_path):
    out = tmp_path / "report"
    result = runner.invoke(app, ["stream-evaluate", "--synthetic", "--output-dir", str(out)])
    assert result.exit_code == 0, result.output
    assert "Consistency with batch" in result.output
    report = json.loads((out / "stream_eval.json").read_text())
    assert report["consistency"]["same_events"]["equal"]


def test_cli_stream_commands_need_a_broker(tmp_path, monkeypatch):
    def no_kafka():
        raise RuntimeError("Kafka needs the optional stream extra")

    monkeypatch.setattr(broker_mod, "_kafka", no_kafka)
    produce = runner.invoke(app, ["stream-produce", "--synthetic"])
    assert produce.exit_code == 1 and "stream extra" in produce.output
    monkeypatch.setenv("SENTINELGRAPH_STREAM__CHECKPOINT", "none")
    stream = runner.invoke(app, ["stream", "--synthetic", "--output-dir", str(tmp_path)])
    assert stream.exit_code == 1 and "stream extra" in stream.output
