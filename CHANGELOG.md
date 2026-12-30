# Changelog

All notable changes are listed here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and versions follow
[Semantic Versioning](https://semver.org/).

## [0.11.0] - Phase 10: streaming detection

### Added
- `sentinelgraph stream-produce`: replays the auth events in event-time
  order to the `auth-events` topic at `stream.speedup` (default 1,000×),
  with day-end and end-of-replay watermarks.
- `sentinelgraph stream`: the Kafka scorer. It warms up on the days before
  the stream (or loads that state), keeps per-user and graph state in
  memory, updates the 26 features and the new-edge link surprise
  incrementally, and publishes at most one alert per user-day to `alerts`.
  A restarted scorer resumes after its last closed day.
- Time-of-day detectors: ECOD fitted on fit-window days cut at 1-21 h
  (`stream.snapshot_hours`) plus the batch full-day detector, with
  thresholds calibrated together on the validation days for
  `stream.alerts_per_day` alerts per day. No labels, no test data.
- Checkpoints at each day end to a file or Redis (`warm`, `latest` and
  `evaluate` slots, settings fingerprint, SHA-256).
- `sentinelgraph stream-evaluate`: in-process replay of the test window
  with throughput, p50/p99 latency, memory, time to detect per red-team user
  against batch, and a consistency check against batch on the same events
  and against the stored Phase 4/5 tables.
- Optional `stream` extra (confluent-kafka 2.16.2, redis 8.2.1) with
  `requirements-stream.lock`; `Dockerfile` and `docker-compose.yml`
  (Redpanda, Redis, producer, scorer); Makefile targets `setup-stream`,
  `stream-up`, `stream-down`, `stream`, `stream-produce`,
  `stream-evaluate`, `stream-synthetic`.
- CI: the streaming scorer on synthetic data, and an integration test
  against real Redpanda and Redis containers.
- Real-data results in `docs/results/phase10/`.

### Changed
- `features/daily.py` exposes its builder (`FeatureBuilder`,
  `DayAccumulator`, `feed_days`) for the scorer; batch output is unchanged.

### Results (LANL test window, days 15-29)
- Streamed end-of-day features and scores equal batch on all 148,738
  user-days; edge surprises on all 66,091 edges.
- 79,128 events/s read (27,082 scored), 58.0 / 97.1 ms p50 / p99 per
  5,000-event message, peak 2.44 GB, 81 min including the 28.5 min warm-up.
- Time to detect: streaming 3 of 39 red-team users, median -8 h 38 min;
  batch top 50 per day 6 of 39, median 11 h 24 min.

### Not done
- The real-data replay through Redpanda: Docker Desktop did not start on
  the laptop. The Kafka path is tested on synthetic data.

## [0.10.0] - Phase 9: investigation agent

### Added
- `sentinelgraph investigate --user --day`: a tool-calling investigation of
  one alert, giving a pydantic incident report and its markdown (summary,
  severity, evidence citing event IDs, ATT&CK techniques by ID, attack path,
  next steps, confidence).
- Exactly four tools: `get_user_timeline` (stable event IDs),
  `get_user_baseline`, `get_graph_path` and `search_attack` (the Phase 8
  retriever). All are clipped to the alert day.
- Guardrails: a post-check confirms every cited event ID, technique ID, hop,
  clock time and number came from a tool output; failing reports are
  regenerated with the errors (up to 3 attempts), then flagged. Weak-signal
  alerts must be reported as "insufficient evidence".
- Providers chosen by `SENTINELGRAPH_AGENT__PROVIDER`: `anthropic`, `openai`,
  `ollama` (official SDKs, optional `agent` extra, `requirements-agent.lock`)
  and an offline `template` mode for tests and CI. Anthropic requests use
  server-side refusal fallbacks by default.
- Cost and latency per report, from a configurable price table.
- `sentinelgraph agent-evaluate`: citation validity and numeric consistency
  over all test alerts, first draft and final, with bootstrap intervals;
  writes `eval/reports_to_label.csv` (30 reports, human-label columns left
  empty, never overwritten once labelled).
- `sentinelgraph agent-score-labels`: rates with Wilson intervals.
- CI runs the agent on the synthetic fixture, and the provider tests against
  the real SDKs on Python 3.12.

### Results (real LANL test window, template provider)
- 750 of 750 reports pass the post-check on the first draft: 3,619 of 3,619
  event citations, 2,145 of 2,145 technique citations and 14,624 of 14,624
  numbers. True by construction for the template, so this checks the tools
  and the post-check, not a model.
- 35 weak-signal alerts, all reported as insufficient evidence.
- 44 min for 750 reports (3.4 s each), peak memory 2.9 GB.

### Fixed
- Report file names are valid on Windows (LANL user names include `?`).

## [0.9.0] - Phase 8: retrieval over MITRE ATT&CK

### Added
- `sentinelgraph attack-ingest`: downloads ATT&CK Enterprise v20.2 from
  `mitre/cti`, checks its SHA-256 and records the version.
  - Parses techniques and sub-techniques with tactics, platforms,
    descriptions and detection guidance (detection strategies, analytics
    and data components).
  - Chunks by technique (120-word windows, 30 overlap): 706 techniques,
    2,372 chunks.
- Hybrid retrieval:
  - native BM25;
  - `all-MiniLM-L6-v2` embeddings in an exact FAISS index;
  - reciprocal rank fusion;
  - a `ms-marco-MiniLM-L6-v2` cross-encoder reranker.
- Models are pinned to Hugging Face revisions, in a new optional `rag` extra
  with `requirements-rag.lock` (CPU PyTorch; no base pin changes).
- Query construction from an alert's evidence: top reasons, authentication
  and logon types, ticket requests, account kind, path. The query never
  names a technique.
- `sentinelgraph attack-search`: free text or `--user/--day`.
- `sentinelgraph attack-evaluate`: Recall@5, Hit@5 and MRR for BM25, dense,
  hybrid and hybrid + reranker, with bootstrap intervals and paired
  differences, on `eval/attack_gold.yaml`. That file holds 40 pairs, a draft
  awaiting the owner's review.
- Make targets `setup-rag`, `attack-ingest`, `attack-evaluate` and
  `attack-fixture`. CI runs BM25 on a small STIX fixture, and the real
  models on Python 3.12.
- Real results in `docs/results/phase8/`:
  - hybrid Recall@5 0.625 (BM25 0.537, dense 0.562);
  - the reranker has the best MRR (0.487) but Recall@5 0.512.

### Fixed
- Model downloads no longer use a stored Hugging Face login; an expired one
  made them fail with HTTP 401.

## [0.8.0] - Phase 7: explainability

### Added
- `sentinelgraph explain` (`make explain`, `make explain-synthetic`):
  - Every alert (the top 50 user-days per day by ECOD) gets its top 5
    reasons in plain language. Each compares the value with the user's own
    previous 30 days (median, MAD, robust z; earlier days only) and with
    all fit-window user-days.
  - `--user/--day` explains one user-day.
- Exact attributions: ECOD's per-feature terms, which add up to its score.
- Global view: how often each feature is a top reason, overall and in
  red-team alerts, how often the reason is a low value, and how many alerts
  are habitual outliers (no reason above 1.5× the user's own median).
- Sanity checks:
  - additivity;
  - deletion (neutralising the top reasons drops 99% of test alerts,
    against 72% for random features);
  - on synthetic data, the planted attacker is alerted for planted reasons.
- Real-data results in `docs/results/phase7/`.

### Changed
- ECOD and COPOD leave out features with a single value on the fit window.
  Found by the planted-attacker check; the Phase 6 real-data table
  reproduced unchanged.
- `train` now says it arrives in Phase 11, where saved detectors are first
  needed.

### Fixed
- The deletion check failed on integer feature columns with fractional
  medians.

## [0.7.0] - Phase 6: detector suite and ensemble

### Added
- LOF (novelty mode), ECOD, COPOD and a small bottleneck autoencoder
  (scikit-learn MLP) behind the shared `fit(train, seed)` / `score(rows)`
  interface, with the Isolation Forest and the Phase 5 link score.
- ECOD and COPOD score each row against the fit window's empirical CDFs
  only. PyOD's batch scoring mixes the scored batch into the CDFs, which
  would leak later days into earlier scores. A test matches them to PyOD
  one row at a time.
- Weighted `RankAverage`, and an ensemble whose weights come from a grid
  chosen by mean validation PR-AUC over seeds. A test shows the choice is
  unchanged when the whole test window is replaced with noise.
- `sentinelgraph detectors` (`make detectors`, `make detectors-synthetic`):
  the final test table with intervals for every method, including those
  that do not help, and paired differences against the Isolation Forest
  and against distinct source computers.
- Optional MLflow tracking (`.[tracking]` extra, `make setup-tracking`,
  `requirements-tracking.lock`): params, metrics, artefacts and the git
  commit, in a local SQLite store, with telemetry off. CI tests it on
  Python 3.12.
- Real-data results in `docs/results/phase6/`. On test, ECOD (PR-AUC 0.025)
  and COPOD (0.015) beat the Isolation Forest (0.003). LOF, the autoencoder
  and the validation-weighted ensemble (0.127 on validation, 0.013 on test)
  do not hold up. Distinct source computers (0.033) is still best.

### Changed
- pyarrow pinned to 26.0.1 (was 27.0.0) so the tracking extra resolves;
  every Phase 4 and 5 number reproduced unchanged.
- PyOD 3.6.10 added as a development dependency, for the reference test.

## [0.6.0] - Phase 5: graph intelligence

### Added
- Daily authentication edges streamed from Parquet, and time-windowed
  user→host and host→host graphs built from earlier days only. PageRank
  (scipy sparse, daily), Louvain communities (weekly) and hub exclusion.
- 8 graph features per user-day: degree change, new host→host edges,
  PageRank shift, new paths toward central hosts, 2-hop reach growth,
  community crossings, and the top link-surprise scores.
- An explainable link-anomaly model: each new user→host edge is scored by
  −log(edge rarity × community distance × user novelty), with the three
  terms kept as its explanation. No labels, no fitted parameters.
- Attack-path reconstruction: anomalous edges of each flagged user chained
  in time order, drawn as a graph image with a hop table, then checked
  against red-team hops (precision and recall). The report also counts how
  many red-team hops the link model can see at all.
- A rank-average ensemble (mean of within-day percentile ranks).
- A learned link-prediction model, approved as an add-on: node2vec
  embeddings of the fit window's user/host graph (vectorised biased walks,
  gensim skip-gram) and a logistic scorer trained on held-out day-7 pairs
  against popularity-matched negatives. It scores every machine-to-machine
  edge, reused ones included. `graph-evaluate` compares it and two
  ensembles, and `attack-paths --model learned` draws paths from it. On
  real data it is worse than the explainable score (validation PR-AUC
  0.014 against 0.044, test 0.0016 against 0.0026) and does not improve
  any ensemble. Reported as a negative result.
- `sentinelgraph build-graph`, `graph-evaluate` and `attack-paths`, with
  `make graph`, `make graph-evaluate`, `make attack-paths` and
  `make graph-synthetic`. CI runs the last two end to end on synthetic data.
- `graph` config section and `paths.graph_dir`.
- Real-data results in `docs/results/phase5/`. On validation, graph
  features lift the Isolation Forest from 0.037 to 0.079 PR-AUC, and the
  ensemble of link score and forest reaches 0.090. On test, the gains are
  about +0.002. Distinct source computers is still best on both windows.
  Attack paths recover red-team movement on validation (59% mean recall on
  attack days) but none on test, where 5 of 59 red-team hops use a new
  edge.

### Changed
- Dependencies: `networkx` and `gensim` added, `scipy` pinned explicitly
  (it was already installed through scikit-learn).
- `render_markdown` and `plot_pr_curves` take a method list and a title, so
  other reports reuse them.

## [0.5.0] - Phase 4: feature engineering and ablation

### Added
- 26 user-day features in five families, each with its security rationale:
  volume (including failure bursts), temporal (hours unusual for the user,
  night share, volume against the usual weekday or weekend, burstiness),
  novelty (first-seen destinations, auth types and source-destination pairs,
  rare hosts), diversity (destination entropy, NTLM share) and peer
  (z-scores against the user's own history, deviation from peers sharing a
  host). History comes from earlier days only.
- A test recomputes every feature with plain pandas and checks all 26 match.
- `sentinelgraph ablate` / `make ablate`: Isolation Forest over cumulative
  feature families with paired bootstrap intervals on each PR-AUC change,
  each family alone, and every feature used directly as a ranking. The
  feature set is chosen on validation by a rule fixed in advance. Writes
  `metrics.json`, `summary.json`, `ablation.md` and `ablation.png`.
- `paired_difference` in the harness: PR-AUC differences with intervals from
  shared user resamples.
- `features` config: burst window, rare-host threshold, unusual-hour share,
  night hours, weekend days, z-score floor.
- Real-data results in `docs/results/phase4/`. All 26 features beat the Phase 3
  forest on validation (PR-AUC 0.037 vs 0.015) but not on test (0.0029 vs
  0.0030). The temporal family lowers PR-AUC on both windows. No forest beats
  the best single features: distinct source computers reaches 0.109 on
  validation and 0.033 on test.
- CI runs the ablation end to end on synthetic data.

### Changed
- The feature table records a feature version and its settings, and is
  rebuilt when either changes.
- The model pipeline uses a signed `log1p`, the same as before for counts.
- The feature build takes 6.0 minutes on the real 30 days (was 2.1).

## [0.4.0] - Phase 3: evaluation harness

### Added
- `sentinelgraph build-features`: one row per user-day, streamed one day at a
  time: the Phase 1 features computed per day, plus first-seen destination
  hosts using only earlier days.
- `sentinelgraph evaluate` / `make evaluate`: fits every detector on the fit
  window (days 0-7) and evaluates on validate (8-14) and test (15-29).
  Metrics: PR-AUC, ROC-AUC, precision and recall at 10, 25 and 50 alerts per
  day, red-team users caught (also counting only users new to the split),
  median time-to-detect, and a user-level rollup. 95% intervals come from a
  cluster bootstrap over users, and stochastic methods run with 5 seeds.
  Features are rebuilt automatically if missing or built for other days.
  Writes `metrics.json`, `comparison.md` and `pr_curves.png`.
- Baselines behind one `fit` / `score` interface: random, failed logins,
  distinct destinations, first-seen destinations, and the Phase 1 Isolation
  Forest used as a ranking.
- Fast weighted PR-AUC and ROC-AUC (`evaluation/ranking.py`), tested to match
  sklearn with ties and weights.
- Real-data results in `docs/results/phase3/`. On the test window the best
  baseline is distinct destinations (PR-AUC 0.0315, 95% CI 0.0018-0.1467;
  random 0.0003). The Isolation Forest reaches 0.0030.
- `evaluation` section in the config; `paths.features_dir`.
- CI runs the harness end to end on synthetic data.
- Dependency: matplotlib.

### Changed
- The synthetic fixture gains one attacker on day 2, so the synthetic test
  split has a positive. It comes from the separate random stream, so earlier
  rows are unchanged (27,188 auth and 261 red-team events).
- Run metadata (git commit, peak memory) moved to `utils/run_info.py`, and
  account-filtering policies to `ingest/accounts.py`.

## [0.3.0] - Phase 2: data pipeline and data card

### Added
- `sentinelgraph ingest`: streams `auth.txt.gz` with pyarrow in configurable
  blocks into zstd Parquet partitioned by day (`data/parquet/auth/day=<d>/`),
  and writes `redteam.parquet`. Optional day window with early stop, row
  limit, and refusal to overwrite without `--overwrite`.
- pandera validation of raw values. Rejected rows are counted by reason
  (`field_count`, `timestamp`, `status`, empty fields) and sampled to
  `rejects_*.csv`. Out-of-order timestamps are counted.
- JSON manifests per ingest: counts, rejects, rows per day, runtime, peak
  memory (psutil), configuration and git commit.
- Account classification (`user`, `machine`, `anonymous`, `system`, `other`)
  stored for source and destination accounts; rules configurable.
- `sentinelgraph profile`: auth volume per day and account type, share of
  `?` values, red-team statistics, verbatim match of red-team events in auth,
  and positives and class balance under three filtering policies. Streams in
  bounded batches.
- Readers for later phases: `read_auth`, `iter_auth_days`,
  `iter_auth_batches`, `available_days`.
- `docs/DATA_CARD.md`; Phase 2 section in `docs/DESIGN.md` with the
  study-window method.
- Malformed-row fixtures; service accounts and `?` values in the synthetic
  fixture (generated from a separate random stream, so earlier rows are
  unchanged).
- Dependencies: pyarrow, pandera, psutil (and types-psutil for mypy).

### Changed
- The demo pipeline's machine-account filter now also excludes service
  accounts, using the shared classification.

- Default ingest block size is now 8 MB instead of 64 MB. Measured on real
  LANL rows, 64 MB blocks peaked at 4.1 GB of memory; 8 MB peaked at 677 MB and
  was faster.
- Manifests and profiles are written with `\n` line endings on every OS.

### Added (real-data run)
- `sentinelgraph splits`: auth events and red-team positives per candidate
  time split, including red-team users new to each split.
- `docs/data/`: data profile, ingest manifests (local paths removed) and split
  tables from the full LANL run.
- Data card filled in from that run. Study window fixed to days 0-29,
  detection population to `users_only`, and splits proposed for Phase 3
  (`docs/DESIGN.md`).

## [0.2.0] - Phase 1: engineering foundation

### Added
- `src/sentinelgraph/` package installed from `pyproject.toml`, with direct
  dependencies pinned exactly and a universal `requirements.lock` for the full
  dependency tree.
- Typer CLI (`sentinelgraph`): `run`, `make-synthetic`, plus `ingest`,
  `build-features`, `train`, `evaluate`, `explain`, `stream` and `serve`. The
  last seven exit with code 2 and name the phase that delivers them.
- Typed configuration: pydantic models, `configs/default.yaml`, and
  `SENTINELGRAPH_*` environment-variable overrides. Invalid or unknown keys
  fail at start-up.
- Structured logging (`event key=value`, or JSON with `--json-logs`).
- `labels/` package for red-team labels, with a test that stops feature, model
  and ingest code from importing it.
- Synthetic fixture moved to `tests/fixtures/`, plus a small hand-written
  planted lateral-movement attacker used in unit tests.
- Tooling: ruff (lint + format), strict mypy, pre-commit hooks, Makefile.
- CI on Python 3.12 and 3.13 runs `make setup`, lint, type check, tests with
  an 80% coverage floor, and a synthetic smoke run. Coverage goes to Codecov.
- `docs/PROJECT_SPEC.md`, `docs/DESIGN.md`, this changelog.

### Changed
- The demo pipeline's red-team comparison is now labelled an in-sample sanity
  check and written to `sanity_check.json`, because it is not a held-out
  evaluation. Synthetic-data metrics were removed from the README.
- Rule alerts below the lowest severity band are now `LOW` instead of `MEDIUM`.
- Minimum Python is 3.12, required by the pinned numpy and scikit-learn.

### Removed
- `requirements.txt` and `requirements-dev.txt` (replaced by `pyproject.toml`
  and `requirements.lock`), `scripts/` (now `sentinelgraph make-synthetic`),
  and `data/sample/` (now `tests/fixtures/`).

## [0.1.0] - Initial prototype and cleanup (PR #1)

### Fixed
- Rule alerts: CRITICAL and HIGH alerts were never printed (indentation bug).
- `requirements.txt` was UTF-16 encoded and missing scikit-learn.
- Placeholder files that should have been folders.

### Added
- Module split, red-team comparison, Isolation Forest pipeline with log
  scaling and save/load, synthetic data generator, tests, CI, README.
