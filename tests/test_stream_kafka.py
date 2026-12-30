"""Phase 10 integration: the scorer against a real Kafka-protocol broker and Redis.

Skipped unless SENTINELGRAPH_TEST_KAFKA names the broker (e.g. localhost:19092);
SENTINELGRAPH_TEST_REDIS (e.g. redis://localhost:6379/0) adds Redis checkpoints.
`make stream-up` starts both; CI runs them as containers.
"""

import os
import threading
import uuid

import pytest

from sentinelgraph.cli import SYNTHETIC_SPLITS
from sentinelgraph.config.settings import SYNTHETIC_AUTH_FILE, Settings
from sentinelgraph.ingest.chunked import ingest_auth
from sentinelgraph.stream.messages import decode_alert

KAFKA = os.environ.get("SENTINELGRAPH_TEST_KAFKA")
REDIS = os.environ.get("SENTINELGRAPH_TEST_REDIS")
pytestmark = pytest.mark.skipif(not KAFKA, reason="set SENTINELGRAPH_TEST_KAFKA to a broker")


def test_scorer_over_kafka_matches_in_process(tmp_path):
    from sentinelgraph.stream.broker import KafkaBroker, ensure_topics
    from sentinelgraph.stream.checkpoint import make_checkpointer
    from sentinelgraph.stream.evaluate import consistency, run_stream_evaluation
    from sentinelgraph.stream.replay import replay
    from sentinelgraph.stream.scorer import consume, warm_up

    settings = Settings()
    settings.evaluation.splits = dict(SYNTHETIC_SPLITS)
    run = uuid.uuid4().hex[:8]  # fresh topics, group and keys: no state from earlier runs
    cfg = settings.stream
    cfg.broker = "kafka"
    cfg.bootstrap_servers = KAFKA
    cfg.events_topic, cfg.alerts_topic = f"auth-events-{run}", f"alerts-{run}"
    cfg.group_id = f"scorer-{run}"
    cfg.batch_events = 500
    cfg.checkpoint = "redis" if REDIS else "file"
    cfg.redis_url = REDIS or cfg.redis_url
    cfg.redis_prefix = f"sentinelgraph:test:{run}"
    cfg.checkpoint_dir = tmp_path / "checkpoint"
    parquet = tmp_path / "parquet"
    ingest_auth(SYNTHETIC_AUTH_FILE, parquet, settings.ingest, settings.accounts)

    scorer, _ = warm_up(
        settings, parquet, 2, make_checkpointer(cfg, "warm"), live=make_checkpointer(cfg, "latest")
    )
    ensure_topics(cfg)
    consumer = KafkaBroker(cfg, consume=[cfg.events_topic])
    alerts: list[dict] = []
    worker = threading.Thread(
        target=consume,
        args=(scorer, consumer, cfg.events_topic, cfg.alerts_topic, 0.5, 60.0),
        kwargs={"on_alert": alerts.append},
    )
    worker.start()
    producer = KafkaBroker(cfg)
    stats = replay(producer, cfg.events_topic, parquet, [2], cfg.batch_events, 0.0)
    producer.close()
    worker.join(timeout=120)
    consumer.close()
    assert not worker.is_alive() and scorer.finished
    assert scorer.metrics.events == stats.events

    checks = consistency(scorer, None, None)
    assert checks["same_events"]["equal"] and checks["edges_same_events"]["equal"]

    # The same alerts as the in-process broker, and all of them on the alerts topic.
    cfg.broker, cfg.checkpoint = "memory", "none"
    reference = run_stream_evaluation(settings, parquet, None, None, tmp_path / "ref")
    assert len(alerts) == reference["alerts"]["total"]
    reader = KafkaBroker(cfg, consume=[cfg.alerts_topic])
    published = []
    for _ in range(200):
        message = reader.poll(cfg.alerts_topic, 0.5)
        if message is not None:
            published.append(decode_alert(message))
        if len(published) == len(alerts):
            break
    reader.close()
    assert {a["alert_id"] for a in published} == {a["alert_id"] for a in alerts}

    if REDIS:  # a restarted scorer resumes from the Redis checkpoint
        cfg.checkpoint = "redis"
        live = make_checkpointer(cfg, "latest")
        _, info = warm_up(
            settings, parquet, 2, make_checkpointer(cfg, "warm"), live=live, resume=True
        )
        assert info == {"source": "checkpoint (latest)", "checkpoint_day": 2}
