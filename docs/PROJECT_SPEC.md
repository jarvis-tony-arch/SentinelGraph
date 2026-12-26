# SentinelGraph — Project Upgrade Spec for Claude Code

> How to use: save this file in the repo as `docs/PROJECT_SPEC.md`, open Claude Code in the repo, and say:
> **"Read docs/PROJECT_SPEC.md fully, then start with Phase 0. Follow the working rules exactly."**

---

## 1. Your role

You are a senior ML engineer and security data scientist pairing with me, a 3rd-year B.Tech CSE student. Your job is to turn SentinelGraph into a **production-grade, rigorously evaluated, graph-based insider-threat and lateral-movement detection system with grounded LLM explanations**. I must be able to explain and defend every line in an interview, so teach as you build: explain design choices briefly in comments and in `docs/DESIGN.md`.

## 2. Current state of the repo

- `src/parser/auth_parser.py` reads only the first 10,000 rows of LANL `auth.txt.gz` and prints summary stats and failed-login alerts.
- `src/features/user_features.py` builds 7 per-user count features plus a hand-weighted risk score.
- `src/models/anomaly_detector.py` trains StandardScaler + IsolationForest (contamination=0.02) and prints predictions.
- There is no evaluation, no tests, and no graph (despite the name). Output is mostly `print`. `requirements.txt` is UTF-16 encoded and missing scikit-learn.

## 3. North star

Every feature must help answer three questions:
1. **Does it catch real attackers?** Measured against the LANL red-team labels, against strong baselines, on held-out time.
2. **How fast?** Time-to-detect from the first red-team event, in a streaming setting.
3. **Can an analyst trust and act on it?** Grounded, cited, evaluated explanations.

The headline result we want, filled with REAL numbers:
> "Detected X of Y red-team compromised accounts at Z% precision within an alert budget of K alerts/day, with a median time-to-detect of T minutes, outperforming the best heuristic baseline by D PR-AUC points."

## 4. Working rules (non-negotiable)

1. **Phased delivery.** At the end of each phase: run lint + tests, show me a short summary with the actual metrics, update `CHANGELOG.md`, commit with a conventional commit message (`feat:`, `fix:`, `test:`, `docs:`), then **STOP and wait for my go-ahead**.
2. **No fabricated numbers.** Every metric in the README, model card or dashboard must come from a script in this repo that I can re-run with one command. If something didn't work, report it.
3. **Labels are for evaluation only.** The detector is unsupervised or self-supervised. Never train on red-team labels. Any threshold tuning happens on a validation time window, never on the test window.
4. **No temporal leakage.** Split by time: fit on early days, validate on middle days, test on later days. Features at time t may only use data before t.
5. **Data handling.** I'll download LANL myself (it requires accepting terms). Ask me for the paths. Never commit raw data. Keep a tiny synthetic dataset under `tests/fixtures/` for tests and CI.
6. **Laptop-friendly.** Stream gzip files in chunks and write processed data to Parquet. Target 8–16 GB RAM. Document runtime for each pipeline step.
7. **Ask before** adding heavy dependencies (e.g. PyTorch Geometric), changing the overall architecture, or deleting anything.
8. **I label human evaluation data myself.** Generate the labeling sheets. Never fill in the human-label columns.

## 5. Target architecture

```
LANL auth + redteam (gz)
        │  chunked ingest → Parquet (partitioned by day)
        ▼
 Feature store (per user × time window)
   ├── behavioral features (counts, rates, time-of-day profiles)
   ├── graph features (user–host and host–host auth graphs)
   └── novelty features (first-seen edges, rare hosts)
        ▼
 Detectors (unsupervised, compared in one harness)
   IsolationForest · LOF · ECOD/COPOD · Autoencoder · Graph link-anomaly model
        ▼
 Ensemble ranker → alert budget (top-K per day)
        ▼
 Streaming layer (Kafka replay → online scoring → alerts topic)
        ▼
 Investigation layer (RAG over MITRE ATT&CK + evidence tools → grounded incident report)
        ▼
 FastAPI service + Streamlit SOC dashboard
```

## 6. Target repo structure

```
sentinelgraph/
├── src/sentinelgraph/
│   ├── config/          # pydantic settings + YAML configs
│   ├── ingest/          # chunked readers, schema validation, parquet writer
│   ├── labels/          # red-team label joins (evaluation only)
│   ├── features/        # behavioral, temporal, graph, novelty
│   ├── models/          # detectors behind one common interface
│   ├── graph/           # graph construction, graph features, link-anomaly model
│   ├── evaluation/      # metrics, baselines, splits, bootstrap CIs, reports
│   ├── explain/         # feature attributions (SHAP / z-score contributions)
│   ├── rag/             # ATT&CK ingest, chunking, hybrid retrieval, reranking
│   ├── agent/           # investigation tools + report generation
│   ├── streaming/       # Kafka producer/consumer, online state, scorer
│   ├── api/             # FastAPI app
│   └── cli.py           # `sentinelgraph <command>`
├── dashboard/           # Streamlit app
├── eval/                # one-command evaluation scripts + labeling sheets
├── configs/             # experiment YAMLs
├── docs/                # DESIGN.md, MODEL_CARD.md, DATA_CARD.md, THREAT_MODEL.md, PROJECT_SPEC.md
├── tests/               # unit + integration tests, synthetic fixtures
├── docker/              # Dockerfiles, docker-compose (api, dashboard, kafka)
├── .github/workflows/   # CI
├── Makefile
├── pyproject.toml
└── README.md
```

---

## 7. Phases

### Phase 0 — Audit (no code changes)
- Read the entire repo. Report bugs, inconsistencies, dead code and risks (for example, the indentation bug in the alert loop in `auth_parser.py`, where alerts only print for MEDIUM severity).
- Propose a phase-by-phase plan with time estimates. Wait for approval.

### Phase 1 — Engineering foundation
- Convert to a `src/` package with `pyproject.toml`. Pin dependencies. Fix the UTF-16 `requirements.txt`, or replace it with pyproject.
- Tooling: `ruff` (lint + format), `mypy` (type checking on core modules), `pre-commit`, a `Makefile` with targets: `setup`, `lint`, `test`, `ingest`, `features`, `train`, `evaluate`, `serve`, `dashboard`.
- Use `logging` with structured messages instead of print. Typed config via pydantic plus YAML.
- CLI built with Typer: `ingest`, `build-features`, `train`, `evaluate`, `explain`, `stream`, `serve`.
- pytest with a synthetic fixture that includes a planted "attacker" who does lateral movement. Target ≥80% coverage on core modules.
- GitHub Actions: lint + type check + tests on every push. Add a coverage badge.
- **Acceptance:** `make setup && make test` passes on a fresh clone with no LANL data.

### Phase 2 — Data pipeline and data card
- Chunked ingest of `auth.txt.gz` (time, src_user@domain, dst_user@domain, src_computer, dst_computer, auth_type, logon_type, auth_orientation, outcome) and `redteam.txt.gz` (time, user@domain, src_computer, dst_computer) into day-partitioned Parquet.
- Validate the schema with pandera or pydantic. Count and log malformed rows.
- Inspect `redteam.txt.gz` and report: event count, unique compromised users, time range, and computers involved.
- Define the study window. It must cover red-team activity plus enough history before it for baselines, and fit on a laptop. Justify the choice in DESIGN.md.
- Handle machine accounts (`$` suffix), `ANONYMOUS LOGON` and `?` values explicitly. Report how each choice affects user counts and positives.
- Write `docs/DATA_CARD.md`: source, license/terms, fields, volume, class balance, known biases (red-team labels are incomplete: unlabeled ≠ benign).

### Phase 3 — Evaluation harness (the backbone; build before improving models)
- **Unit of detection:** user per day (primary), with user-level rollup as a secondary view.
- **Time splits:** train / validation / test by day. Document the dates.
- **Metrics suited to extreme imbalance:** PR-AUC (primary), ROC-AUC, precision@K and recall@K at analyst alert budgets (K = 10, 25, 50 alerts/day), and the **number of red-team users caught within budget**.
- **Operational metric:** time-to-detect, meaning the delay between a user's first red-team event and their first alert.
- **Statistical rigor:** bootstrap 95% confidence intervals for the headline metrics. Use 5 random seeds for stochastic models and report mean ± std.
- **Baselines (must be beaten):** random ranking; failed-login count; distinct destination hosts; count of first-seen destination hosts; and the current IsolationForest scored as a ranking.
- Output to `results/` as JSON, a markdown comparison table and PR curves (PNG). One command: `make evaluate`.
- **Acceptance:** the baseline table is reproducible end to end.

### Phase 4 — Feature engineering
Implement each feature family with a one-line security rationale in its docstring:
- **Volume and outcome:** events, failures, failure-burst counts within short windows, failure ratio.
- **Temporal:** activity outside the user's own historical hours (per-user baseline, not a global one), weekend/night ratios, session-burstiness.
- **Novelty:** first-seen destination hosts, first-seen auth types, first-seen (src, dst) pairs, rare hosts (accessed by few users historically).
- **Diversity:** entropy of destination hosts, number of distinct logon types, ratio of NTLM to Kerberos.
- **Peer-relative:** deviation from the user's own history (z-score), plus deviation from peers who share similar hosts.
- Run an ablation (each feature family added one at a time) and report the PR-AUC change with confidence intervals.

### Phase 5 — Graph intelligence (the main USP; it's in the name)
- Build time-windowed **user→host** (bipartite) and **host→host** (via user hops) authentication graphs with NetworkX, or igraph if it's faster.
- **Graph features:** degree changes, newly formed edges, PageRank/centrality shifts, 2-hop reach growth, community (Louvain) boundary crossings, and new paths toward high-centrality hosts.
- **Lateral-movement link anomaly model:** score each new authentication edge by how unlikely it is given the historical graph. Start simple and explainable (edge rarity × community distance × user novelty). Then, with my approval, add a learned link-prediction model (e.g. node2vec embeddings + logistic link scorer, or GraphSAGE in PyTorch Geometric) that is self-supervised on historical edges and never on labels.
- **Attack-path reconstruction:** for each flagged user, chain their anomalous edges in time order into a host path and render it as a graph image.
- Compare graph-based detection against tabular detection and an ensemble, using the same harness.

### Phase 6 — Detector suite and ensemble
- All detectors share one interface: `fit(X_train)`, `score(X) -> anomaly score`.
- Detectors: IsolationForest, LOF (novelty mode), ECOD or COPOD (PyOD), a small autoencoder (reconstruction error), and the graph link-anomaly scorer.
- **Ensemble:** rank-average of normalized scores. Choose ensemble weights on the validation window only.
- Track experiments with **MLflow**: params, metrics, artifacts, and the git commit hash.
- **Acceptance:** a final results table on the TEST window, with confidence intervals, including methods that did not help.

### Phase 7 — Explainability
- Per-alert attribution: SHAP for tree-based scores, or per-feature contribution via robust z-scores. Show the top 5 reasons in plain language (e.g. "authenticated to 37 first-seen hosts, 9× the user's own 30-day median").
- Global view: which features drive alerts overall. Run sanity checks to confirm that attributions make sense on the planted synthetic attacker.

### Phase 8 — RAG over MITRE ATT&CK (grounded knowledge layer)
- Ingest the ATT&CK Enterprise STIX bundle from the `mitre/cti` GitHub repo: techniques and sub-techniques, tactics, descriptions, detection guidance, data sources. Record the ATT&CK version used.
- Chunk by technique with metadata (ID, tactic, platforms).
- **Hybrid retrieval:** BM25 + dense embeddings (sentence-transformers; FAISS or Chroma), fused with reciprocal rank fusion, then a cross-encoder reranker.
- **Query construction:** convert the alert's structured evidence (top features, graph path, auth types) into a retrieval query.
- **Retrieval evaluation:** build a gold set of 40 alert-pattern → expected-technique pairs (e.g. many first-seen remote logons → T1021 Remote Services, credential use across hosts → T1078 Valid Accounts). Report Recall@5 and MRR for BM25 vs dense vs hybrid vs hybrid + reranker.

### Phase 9 — Investigation agent (grounded incident reports)
- Use a tool-calling LLM loop with these tools only:
  - `get_user_timeline(user, start, end)` returns events with stable event IDs
  - `get_user_baseline(user)`
  - `get_graph_path(user, window)`
  - `search_attack(query)` (the Phase 8 retriever)
- **Output:** a structured incident report (pydantic schema) plus a markdown rendering: summary, severity, evidence (each claim cites event IDs), mapped ATT&CK techniques (cited by ID from retrieval), attack path, recommended next investigative steps, and confidence level.
- **Guardrails:**
  - The LLM may only state facts that appear in tool outputs.
  - A post-check validator confirms that every cited event ID exists and every number in the report matches the tool output. Reports that fail the check are regenerated or flagged.
  - The report must say "insufficient evidence" when the signal is weak.
- Make the provider pluggable via environment variables (Anthropic / OpenAI / local Ollama). Add an **offline template mode** so tests and CI run with no API key.
- **Evaluation:**
  - Automatic: citation validity rate and numeric-consistency rate across all test alerts.
  - Human: `eval/reports_to_label.csv` with 30 sampled reports and empty columns for `technique_correct`, `faithful`, `actionable` (y/n). **I label these myself.** Then add a scoring script.
- Track cost and latency per report.

### Phase 10 — Real-time streaming detection
- Add docker-compose with Kafka (or Redpanda), the API and the dashboard.
- **Producer:** replays LANL auth events in event-time order at a configurable speed-up (e.g. 1000×).
- **Consumer/scorer:** keeps rolling per-user and graph state (in memory, with an optional Redis backend), computes features incrementally, scores events, and publishes to an `alerts` topic.
- **Measure:** throughput (events/sec), p50/p99 scoring latency, memory footprint, and streaming time-to-detect per red-team user. Confirm the streaming scores match batch scores on the same window (consistency test).

### Phase 11 — Serving and SOC dashboard
- **FastAPI:** `/alerts`, `/alerts/{id}`, `/users/{user}/timeline`, `/investigate/{alert_id}`, `/health`, `/metrics` (Prometheus format). Use OpenAPI docs and pydantic schemas.
- **Streamlit SOC dashboard:**
  - Live alert queue ranked by ensemble score
  - Per-user drill-down: timeline, baseline vs current, top reasons
  - Interactive attack-path graph (pyvis)
  - Incident report with clickable citations
  - Model comparison page with the evaluation results
- **Public demo:** deploy the dashboard on Hugging Face Spaces or Streamlit Community Cloud using a precomputed, small, redistributable demo slice, or synthetic data if LANL terms forbid redistribution. Check the terms and tell me.

### Phase 12 — Documentation and presentation
- **README:**
  - One-paragraph pitch
  - Headline results with confidence intervals
  - Architecture diagram (mermaid)
  - Demo GIF and live demo link
  - Quick start (docker-compose up)
  - Results tables and PR curves
  - Ablations
  - Limitations
  - Future work
  - Citation of the LANL dataset
- `docs/MODEL_CARD.md`: intended use, out-of-scope use, metrics, failure modes, ethical considerations (insider-threat monitoring and privacy, false-positive cost).
- `docs/THREAT_MODEL.md`: which attacker behaviors the system can and cannot see in auth logs.
- `docs/DESIGN.md`: key decisions and the alternatives rejected.
- Script a 2-minute demo video (a shot list is enough). I'll record it.
- Draft a technical blog post (`docs/blog_post.md`) covering the problem, approach, results and lessons. Do not overstate results.

---

## 8. Definition of done

- [ ] `git clone && make setup && make test` passes; CI is green; coverage ≥80% on core modules
- [ ] `make evaluate` reproduces every number in the README
- [ ] Test-window results beat the best heuristic baseline, with confidence intervals (or the README honestly says they don't)
- [ ] Graph-based detection and attack-path reconstruction work on real red-team users
- [ ] RAG retrieval evaluated (Recall@5, MRR) with an ablation table
- [ ] Incident reports pass automatic citation and number checks; human labels scored
- [ ] Streaming replay reports throughput, p99 latency and time-to-detect
- [ ] Dashboard deployed with a public link; demo GIF in the README
- [ ] Model card, data card, threat model and design docs written

Start with **Phase 0**. Do not write code until I approve the plan.
