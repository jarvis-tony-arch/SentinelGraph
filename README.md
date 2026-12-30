# SentinelGraph

[![CI](https://github.com/jarvis-tony-arch/SentinelGraph/actions/workflows/ci.yml/badge.svg)](https://github.com/jarvis-tony-arch/SentinelGraph/actions/workflows/ci.yml)
[![codecov](https://codecov.io/gh/jarvis-tony-arch/SentinelGraph/branch/main/graph/badge.svg)](https://codecov.io/gh/jarvis-tony-arch/SentinelGraph)

**Graph-based insider-threat and lateral-movement detection on enterprise authentication logs.**

SentinelGraph is being built into a rigorously evaluated detection system for the
[LANL *Comprehensive, Multi-Source Cyber-Security Events*](https://csr.lanl.gov/data/cyber1/)
dataset. It will combine behavioural, graph and novelty features, unsupervised detectors,
streaming scoring and grounded incident reports. The full plan is in
[`docs/PROJECT_SPEC.md`](docs/PROJECT_SPEC.md), and design decisions are in
[`docs/DESIGN.md`](docs/DESIGN.md).

> **Data:** the full LANL auth log (1,051,430,459 events, 58 days) ingests with
> 0 rejected rows. The red team has 749 events by 104 users on days 1-29. Details
> are in the [data card](docs/DATA_CARD.md).
>
> **Baseline results (Phase 3), held-out test days 15-29:** the best baseline,
> ranking user-days by the number of distinct destination hosts, reaches PR-AUC
> 0.032 (95% CI 0.002-0.147; random 0.0003) and catches 6 of 39 red-team users at 50
> alerts a day, but none of the 9 users new to the test window. The Phase 1 Isolation
> Forest reaches 0.003. Full table: [`docs/results/phase3/comparison.md`](docs/results/phase3/comparison.md);
> reproduce with `make evaluate`.
>
> **Feature ablation (Phase 4):** 26 features in five families. With all of them, the
> Isolation Forest improves on validation (PR-AUC 0.015 → 0.037, paired 95% CI of the
> gain +0.003 to +0.037) but not on test (0.0029 vs 0.0030). The temporal family makes
> it worse on both windows. No forest beats the single-feature rankings yet: distinct
> source computers reaches 0.109 on validation and 0.033 on test. Details:
> [`docs/results/phase4/ablation.md`](docs/results/phase4/ablation.md); reproduce with
> `make ablate`.
>
> **Graph intelligence (Phase 5):** daily user→host and host→host graphs, 8 graph
> features and an explainable link-anomaly score (edge rarity × community distance ×
> user novelty). On validation, graph features lift the Isolation Forest (PR-AUC 0.037 →
> 0.079), and so does a rank-average ensemble of link score and forest (0.090). On test,
> every gain shrinks to about +0.002, and distinct source computers is still best on both
> windows (0.109 / 0.033). Attack paths work on validation: the best one recovers 10 of
> one red-team user's hops in time order. On test they find no red-team hops, because
> only 5 of 59 test red-team hops use a new edge. A learned node2vec link model, which
> also scores reused edges, does worse (0.014 / 0.0016) and adds nothing in ensembles:
> a reproducible negative result. Details:
> [`docs/results/phase5/`](docs/results/phase5/); reproduce with `make graph-evaluate`
> and `make attack-paths`.
>
> **Detector suite (Phase 6):** Isolation Forest, LOF, ECOD, COPOD, an autoencoder and
> the link score behind one interface, plus two rank-average ensembles. Final test
> PR-AUC (95% interval): ECOD 0.025 [0.002, 0.092] and COPOD 0.015 beat the Isolation
> Forest (0.003) with intervals above zero; LOF (0.001) and the autoencoder (0.001) do
> not. The ensemble with weights chosen on validation is best on validation (0.127) but
> drops to 0.013 on test. Distinct source computers is still best on test (0.033), and
> no model beats it: ECOD is the closest, at −0.008 [−0.042, +0.004]. Details:
> [`docs/results/phase6/`](docs/results/phase6/); reproduce with `make detectors`.
>
> **Explainability (Phase 7):** every alert gets its top 5 reasons in plain language,
> for example "Authenticated to 107 hosts never used before, 53.5× this user's median
> over the previous 15 active days (2); top 0.015% of fit-window user-days". The
> per-feature terms are ECOD's own, so they are exact and add up to the score.
> Neutralising an alert's top 5 reasons drops 99% of test alerts from the daily top 50,
> against 72% for 5 random features. The planted synthetic attacker is ranked first for
> the behaviours it was given. Distinct source and destination counts drive most alerts,
> and 41% of test alerts are "habitual": accounts that are always this extreme. Details:
> [`docs/results/phase7/`](docs/results/phase7/); reproduce with `make explain`.
>
> **ATT&CK knowledge layer (Phase 8):** hybrid retrieval over ATT&CK Enterprise v20.2
> (706 techniques): BM25 plus MiniLM embeddings in FAISS, fused with reciprocal rank
> fusion, then a cross-encoder reranker. An alert's evidence becomes a query that never
> names a technique. On a 40-pair gold set (a draft, awaiting review), hybrid reaches
> Recall@5 0.625 [0.487, 0.762] against 0.537 for BM25. The reranker gives the best MRR
> (0.487) but a lower Recall@5 (0.512), because it fills the top 5 with one technique
> family. Details: [`docs/results/phase8/`](docs/results/phase8/); reproduce with
> `make setup-rag attack-ingest attack-evaluate`.
>
> **Investigation agent (Phase 9):** a tool-calling loop over four tools (timeline with
> stable event IDs, user baseline, graph path, ATT&CK search) writes a structured incident
> report. A post-check confirms every cited event ID, technique, hop and number came from a
> tool output, regenerates failing reports and flags the rest, and requires "insufficient
> evidence" on weak signals. Providers: Anthropic, OpenAI, Ollama, or an offline template.
> With the template, all 750 test reports pass (14,624 of 14,624 numbers consistent), which
> checks the plumbing, not a model; 30 reports await human labels. Details:
> [`docs/results/phase9/`](docs/results/phase9/); reproduce with `make agent-evaluate`.
>
> **Streaming detection (Phase 10):** a replay producer sends events in event-time order to
> Redpanda (or an in-process broker); the scorer keeps per-user and graph state in memory,
> updates the features and link surprise incrementally, alerts during the day with
> time-of-day detectors, and checkpoints to Redis or a file. On the test window, its
> end-of-day features, scores and edge surprises equal batch on all 148,738 user-days and
> 66,091 edges. It reads 79 k events/s (27 k scored) at 58 ms p50 / 97 ms p99 per 5,000-event
> message and 2.4 GB peak memory. It detects 3 of 39 red-team users, with a median of 8.6 h
> *before* their first red-team event that day; the batch top 50 detects 6, 11.4 h after.
> Details: [`docs/results/phase10/`](docs/results/phase10/); reproduce with
> `make stream-evaluate`.

## Status

| Phase | Scope | Status |
| --- | --- | --- |
| 0 | Audit and plan | ✅ Done |
| 1 | Engineering foundation: package, config, CLI, tooling, CI | ✅ Done |
| 2 | Chunked ingest to Parquet, data card | ✅ Done |
| 3 | Evaluation harness: time splits, baselines, confidence intervals | ✅ Done |
| 4 | Feature engineering and ablations | ✅ Done |
| 5 | Graph features, link-anomaly model, attack paths | ✅ Done |
| 6 | Detector suite and ensemble | ✅ Done |
| 7 | Explainability | ✅ Done |
| 8 | RAG over MITRE ATT&CK | ✅ Done (gold set awaiting review) |
| 9 | Investigation agent | ✅ Done (template run; human labels and a real-provider run pending) |
| 10 | Streaming detection | ✅ Done (Kafka replay of real data pending: Docker did not start on the laptop) |
| 11 | API and SOC dashboard | Planned |
| 12 | Documentation and presentation | Planned |

## Quick start

Requires Python 3.12 or newer.

```bash
git clone https://github.com/jarvis-tony-arch/SentinelGraph.git
cd SentinelGraph
make setup          # creates .venv and installs pinned dependencies
make test           # lint-free code, tests with coverage
make run-synthetic  # demo pipeline on the bundled synthetic data
```

With the LANL files in `data/raw/`:

```bash
make ingest         # stream auth + redteam into day-partitioned Parquet
make profile        # data profile and red-team statistics -> results/data/
```

Without `make` (for example on Windows):

```bash
python -m venv .venv
.venv\Scripts\activate          # macOS/Linux: source .venv/bin/activate
pip install -r requirements.lock
pip install --no-deps -e .
pytest
sentinelgraph run --synthetic
```

## CLI

```bash
sentinelgraph --help
sentinelgraph run --synthetic                   # demo pipeline on synthetic data
sentinelgraph run --nrows 5000000               # demo pipeline on LANL data in data/raw/
sentinelgraph run --config configs/my_exp.yaml  # use another config
sentinelgraph make-synthetic                    # regenerate tests/fixtures/
sentinelgraph ingest                            # LANL gz -> data/parquet/
sentinelgraph ingest --start-day 0 --end-day 10 # only a day range
sentinelgraph ingest --synthetic --overwrite    # try it without LANL data
sentinelgraph profile                           # -> results/data/data_profile.md
sentinelgraph splits --split fit:0-7 --split test:8-29  # positives per time split
sentinelgraph build-features                    # user-day features -> data/features/
sentinelgraph evaluate                          # baselines on held-out days -> results/evaluation/
sentinelgraph evaluate --synthetic              # the same harness without LANL data
sentinelgraph ablate                            # feature-family ablation -> results/ablation/
sentinelgraph build-graph                       # daily graphs + graph features -> data/graph/
sentinelgraph graph-evaluate                    # graph vs tabular vs ensembles -> results/graph/
sentinelgraph attack-paths                      # paths of flagged users -> results/graph/attack_paths/
sentinelgraph attack-paths --split validate     # the same on the validation days
sentinelgraph attack-paths --model learned      # paths from the node2vec link model
sentinelgraph detectors                         # detector suite + ensembles -> results/detectors/
sentinelgraph detectors --no-track              # the same without MLflow logging
sentinelgraph explain                           # explained alerts, global view, checks -> results/explain/
sentinelgraph explain --user U1@DOM1 --day 17   # the top 5 reasons for one user-day
sentinelgraph attack-ingest                     # ATT&CK Enterprise -> data/attack/
sentinelgraph attack-search "many failed logons"        # top 5 techniques for a query
sentinelgraph attack-search --user U1@DOM1 --day 17     # ... for an alert's evidence
sentinelgraph attack-evaluate                   # Recall@5 / MRR on the gold set -> results/attack/
sentinelgraph investigate --user U1@DOM1 --day 17       # incident report for one alert
sentinelgraph agent-evaluate                    # reports for every test alert -> results/agent/
sentinelgraph agent-score-labels                # score eval/reports_to_label.csv
sentinelgraph stream-evaluate                   # replay the test window in-process -> results/stream/
sentinelgraph stream                            # Kafka scorer: consume auth-events, publish alerts
sentinelgraph stream-produce                    # replay to Kafka at stream.speedup (default 1,000x)
```

`train` and `serve`
already exist. Until their phase is delivered, they exit with code 2 and say which
phase that is.

The current `run` command is the Phase 1 demo pipeline. It loads events, raises
failed-login alerts, builds per-user features and scores users with an Isolation
Forest. Its red-team comparison is an **in-sample sanity check**: it scores the
same data it trained on, so it is not a valid evaluation. Phase 3 replaces it.

## Configuration

Defaults live in [`configs/default.yaml`](configs/default.yaml) and are validated
by pydantic. Override any value with another YAML file (`--config`) or an environment
variable:

```bash
SENTINELGRAPH_MODEL__CONTAMINATION=0.05 sentinelgraph run --synthetic
```

## Data

The LANL dataset is large and is downloaded through a short form on the LANL site, so it is not included. Download
`auth.txt.gz` and `redteam.txt.gz` into `data/raw/`, which is git-ignored. See
[`data/README.md`](data/README.md).

## Development

| Command | What it does |
| --- | --- |
| `make lint` / `make format` | ruff checks / auto-fix |
| `make typecheck` | strict mypy on `src/sentinelgraph` |
| `make test` | pytest with coverage; fails below 80% |
| `make check` | everything CI runs |
| `make lock` | re-pin `requirements.lock` and the tracking, rag, agent and stream locks (needs `uv`) |
| `make setup-tracking` | `make setup` plus the optional MLflow extra |
| `make setup-rag` | `make setup` plus the optional rag extra (CPU PyTorch, sentence-transformers, FAISS) |
| `make setup-agent` | `make setup` plus the optional agent extra (Anthropic and OpenAI SDKs) |
| `make setup-stream` | `make setup` plus the optional stream extra (confluent-kafka, redis) |
| `make stream-up` / `make stream-down` | start / stop Redpanda and Redis with docker compose |

`make setup` installs pre-commit hooks that run ruff, mypy and basic file checks
on every commit.

**Experiment tracking (optional).** With `make setup-tracking` (or
`pip install -r requirements-tracking.lock`), `sentinelgraph detectors` also logs
each run to MLflow: its settings, every mean metric, the files it wrote and the git
commit. Runs are stored in `mlflow.db` and `mlruns/` (both gitignored); browse
them with `mlflow ui --backend-store-uri sqlite:///mlflow.db`. MLflow's usage
telemetry is switched off. Without the extra, nothing is logged and every number
is still in the results folder.

**Dense retrieval (optional).** `attack-search` and `attack-evaluate` use BM25 on a
plain install. The dense, hybrid and reranked modes need `make setup-rag` (or
`pip install -r requirements-rag.lock`), which installs CPU-only PyTorch. The two
models (about 110 MB) download from Hugging Face on first use, pinned to a revision.

**Investigation agent providers (optional).** The agent runs offline with the
template provider by default. For a language model, `make setup-agent`, then set
`SENTINELGRAPH_AGENT__PROVIDER` to `anthropic` (with `ant auth login` or
`ANTHROPIC_API_KEY`; default model `claude-opus-5-6`), `openai` or `ollama` (both
need `SENTINELGRAPH_AGENT__MODEL`). Paid providers cost money per report; the cost is
in `agent_eval.md`. See [`docs/results/phase9/`](docs/results/phase9/README.md).

**Streaming over Kafka (optional).** `stream-evaluate` needs nothing extra. For a
real broker: `make setup-stream stream-up`, then `make stream` in one terminal and
`make stream-produce` in another (Redpanda on `localhost:19092`, Redis on 6379). Or
run the whole stack in containers with `docker compose up --build`; on Linux, set
`SENTINELGRAPH_UID=$(id -u)` and `SENTINELGRAPH_GID=$(id -g)` so the mounted `data/`
and `results/` stay yours. The API and dashboard join the compose file in Phase 11.

Changes are listed in [`CHANGELOG.md`](CHANGELOG.md).

## Project structure

```
src/sentinelgraph/
├── config/      # pydantic settings, YAML loading
├── ingest/      # chunked gz -> Parquet ingest, pandera validation, account types
├── labels/      # red-team labels, evaluation only
├── features/    # 26 user-day features in 5 families (streamed, no look-ahead)
├── graph/       # daily auth graphs, graph features, link-anomaly model, attack paths
├── models/      # detectors behind one fit/score interface (IF, LOF, ECOD, COPOD, autoencoder), ensembles
├── explain/     # per-alert reasons (exact ECOD terms, user baselines), global view, sanity checks
├── attack/      # ATT&CK ingest, BM25 + dense + RRF + reranker, query builder, gold-set evaluation
├── agent/       # investigation tools, providers, report schema, post-check, evaluation
├── stream/      # replay producer, brokers, incremental state, streaming scorer, checkpoints
├── evaluation/  # time-split harness, bootstrap CIs, reports, data profile
├── utils/       # structured logging, run metadata
├── synthetic.py # synthetic LANL-format data generator
├── pipeline.py  # Phase 1 demo pipeline
└── cli.py       # `sentinelgraph` command
configs/         # experiment YAMLs
docs/            # spec, design notes, data card, real-data results
tests/           # pytest suite and synthetic fixtures
```

## Runtimes

**Real LANL data,** full files, on a 16-core, 24 GB Windows laptop:

| Step | Data | Time | Peak memory |
| --- | --- | --- | --- |
| `sentinelgraph ingest` | 1,051,430,459 auth events (7.1 GiB gz) | 25.6 min (684,613 rows/s) | 868 MB |
| `sentinelgraph profile` | same, 58 days | 9.0 min | not measured (about 1.9 GB seen mid-run) |
| `sentinelgraph splits` | same | seconds | |
| `sentinelgraph evaluate`: features | days 0-29, 509 M events -> 301,462 user-days | 125 s | 2.4 GB |
| `sentinelgraph evaluate`: harness | 5 methods × 5 seeds × 2 splits, 1,000 bootstrap resamples | 71 s | |
| `sentinelgraph build-features` (Phase 4, 26 features) | days 0-29 -> 301,462 user-days | 6.0 min | 2.65 GB |
| `sentinelgraph ablate`: harness | 38 detectors × 2 splits, 1,000 bootstrap resamples | 16 min | |
| `sentinelgraph build-graph` (Phase 5) | days 0-29 -> 4.8 M daily edges, 301,462 user-days | 69 s | 1.7 GB |
| `sentinelgraph graph-evaluate` (with graph build) | 16 detectors × 2 splits, 1,000 bootstrap resamples | 7.5 min | |
| `sentinelgraph attack-paths` | test / validate split | 22 s / 9 s | |
| learned link model (node2vec, in `build-graph` and `graph-evaluate`) | fit days 0-7, 2.37 M edges scored | 102 s | 0.93 GB |
| `sentinelgraph attack-ingest` (Phase 8) | ATT&CK v20.2 bundle (47 MB) -> 2,372 chunks | 1.9 s (after download) | |
| `sentinelgraph attack-evaluate` (Phase 8) | 40 gold pairs × 4 modes, models on CPU | 96 s (51 s models and embeddings) | 1.2 GB |
| `sentinelgraph agent-evaluate` (Phase 9, template) | 750 test alerts, hybrid + reranker search | 44 min (3.4 s per report) | 2.9 GB |
| `sentinelgraph stream-evaluate` (Phase 10) | days 15-29, 249 M events (85 M scored), warm-up from Parquet | 81 min (28.5 warm-up + 52.5 streaming) | 2.4 GB |
| `sentinelgraph explain` (Phase 7) | 1,100 alerts, reasons and sanity checks | 5.7 s | 0.36 GB |
| `sentinelgraph detectors` (Phase 6) | 2,052 weight vectors on validation, then 10 methods × 2 splits, 1,000 bootstrap resamples | 4.9 min | 0.75 GB |

The ingest writes 7.3 GB of Parquet. Figures come from the manifests in
[`docs/data/`](docs/data/).

**Synthetic data,** in a 4-core, 15 GB Linux cloud container:

| Step | Data | Time | Peak memory |
| --- | --- | --- | --- |
| `make setup` + `make test` (fresh clone) | synthetic fixture | 22 s (Phase 1) | |
| `sentinelgraph run --synthetic --no-save` | 26,819 events | 1.7 s | |
| `sentinelgraph ingest` (64 MB blocks) | synthetic benchmark, 2.03 M events | 4.5 s (450 k rows/s) | 530 MB |
| `sentinelgraph profile` | same benchmark, 225 days | 4.0 s | 200 MB |

The benchmark repeats the synthetic fixture 75 times with shifted timestamps. It
measures throughput only.

## Dataset citation

A. D. Kent, "Comprehensive, Multi-Source Cyber-Security Events," Los Alamos National
Laboratory, 2015. doi:10.17021/1179829
