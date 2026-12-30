# Phase 10 results: streaming detection

Real LANL data, test window (days 15-29), **in-process broker**, as fast as
possible, on a 16-core, 24 GB Windows laptop, at commit `2eb81c9`. Reproduce with:

```bash
make stream-evaluate          # = sentinelgraph stream-evaluate
```

| File | What it is |
| --- | --- |
| [`stream_eval.md`](stream_eval.md) / [`stream_eval.json`](stream_eval.json) | Throughput, latency, memory, consistency with batch, time to detect per red-team user, alerts per day |
| [`alerts.jsonl`](alerts.jsonl) | The 536 streaming alerts, as published to the `alerts` topic |

## What the numbers say

**Consistency with batch.** At the end of each day, the streamed features
and scores equal batch on every one of the 148,738 test user-days. They are
bit-identical to `FeatureBuilder.finish_day` on the same events, and within
8.9e-16 of the stored Phase 4 table. The new-edge link surprises equal
`GraphBuilder.add_day` and the stored Phase 5 table on all 66,091 edges.

**Throughput and latency.** 249.3 M events (85.3 M in the scored `users_only`
population) in 3,150 s of streaming: 79,128 events/s read, 27,082 scored
events/s. Processing one 5,000-event message takes 58.0 ms at the median
and 97.1 ms at p99. Closing the 15 days (the batch steps) took 43.5 s in all;
each checkpoint is 147 MB and took 0.7 s on average. Peak memory 2.44 GB.
One LANL day takes 210 s of processing on average, so a single scorer keeps
up with a replay at up to about 410× real time. At the default 1,000× (86 s
per day) it falls behind and its alerts come later than the pace implies.

**Warm-up.** Building the state from Parquet (fit days 0-7 with the
time-of-day snapshots, then validation days 8-14 replayed through the
scorer to calibrate the thresholds) took 28.5 min. It is saved as the
`warm` checkpoint, and later runs with the same settings load it.

**Alert budget.** The thresholds were calibrated on the validation days for
50 alerted user-days per day: 350 over 7 days (quantile 0.99744 of every
detector's scores). On the test days the scorer raised 536 alerts, 35.7 per
day (13 to 54), 42 of them at the end of the day.

**Time to detect (red-team labels, evaluation only).** 39 red-team users
are active on the test days.

| | Streaming | Batch (Phase 7 top 50 per day) |
| --- | --- | --- |
| Red-team users detected | 3 of 39 | 6 of 39 |
| Median delay from the first red-team event | -8 h 38 min | 11 h 24 min |

Of the three users streaming detects, it flags U24 15.5 h before its first
red-team event of the day, U66 8.6 h before, and U737 3.0 h after (batch:
7.4, 14.7 and 15.1 h after, at the end of the day). A negative delay means
the account already looked anomalous that day before its red-team activity,
and the scorer allows one alert per user-day. Streaming misses three users
that batch catches at the end of the day: U1145, U12 and U293. Their full-day
scores rank in the day's top 50 but stay below the calibrated full-day
threshold (67.83).

**Read this honestly.** Streaming detects earlier but detects fewer users. It
spends its budget over the whole day with one threshold per detector, while
the batch rule always takes the top 50 of each day once the day is over.
Streaming raises fewer alerts per day than the budget (35.7 against 50),
because the test days score lower than the validation days. 11 of the 536
streaming alerts are on red-team user-days, out of 48 such user-days. The
thresholds were not tuned on the test window, and the labels were not used
to choose them.

## Not run on real data

The one-day replay through Redpanda at 1,000× (`docker compose`, Kafka
end-to-end latency) did not run on the laptop: Docker Desktop's backend
exits at start-up there. The Kafka path is verified on the synthetic fixture
instead:
- through `docker compose`, the scorer and the producer are the same code
  and the batch consistency is equal; end-to-end latency was p50 26.5 ms and
  p99 64.9 ms per 500-event message;
- by `tests/test_stream_kafka.py`, which CI runs against real Redpanda and
  Redis containers.

To run it once Docker works:

```bash
make stream-up setup-stream
SENTINELGRAPH_STREAM__END_DAY=15 make stream            # terminal 1: warm up (or load), then wait
SENTINELGRAPH_STREAM__END_DAY=15 make stream-produce    # terminal 2: day 15 at 1,000x
```
