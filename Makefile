# SentinelGraph developer commands.
# Every pipeline target is a thin wrapper around the `sentinelgraph` CLI, so
# without `make` (e.g. on Windows) you can run the same command directly.

PYTHON ?= python3
VENV   ?= .venv
ifeq ($(OS),Windows_NT)
  BIN := $(VENV)/Scripts
else
  BIN := $(VENV)/bin
endif
CLI := $(BIN)/sentinelgraph

.DEFAULT_GOAL := help
.PHONY: help setup lock lint format typecheck test check run-synthetic synthetic \
        ingest ingest-synthetic profile features train evaluate evaluate-synthetic \
        ablate ablate-synthetic graph graph-evaluate graph-synthetic attack-paths \
        attack-paths-learned detectors detectors-synthetic setup-tracking explain explain-synthetic \
        setup-rag attack-ingest attack-evaluate attack-fixture \
        setup-agent agent-evaluate agent-synthetic agent-labels \
        setup-stream stream-evaluate stream-synthetic stream-produce stream stream-up stream-down \
        serve dashboard clean

help:  ## List targets
	@grep -E '^[a-zA-Z_-]+:.*?## ' $(MAKEFILE_LIST) | awk 'BEGIN {FS = ":.*?## "}; {printf "  %-15s %s\n", $$1, $$2}'

setup:  ## Create .venv and install pinned dependencies + git hooks
	$(PYTHON) -m venv $(VENV)
	$(BIN)/python -m pip install --upgrade pip
	$(BIN)/python -m pip install -r requirements.lock
	$(BIN)/python -m pip install --no-deps -e .
	@if [ -d .git ]; then $(BIN)/pre-commit install; fi

setup-tracking: setup  ## As setup, plus the optional MLflow tracking extra
	$(BIN)/python -m pip install -r requirements-tracking.lock

setup-rag: setup  ## As setup, plus the optional rag extra (CPU PyTorch, sentence-transformers, FAISS)
	$(BIN)/python -m pip install -r requirements-rag.lock

setup-agent: setup  ## As setup, plus the optional agent extra (Anthropic and OpenAI SDKs)
	$(BIN)/python -m pip install -r requirements-agent.lock

setup-stream: setup  ## As setup, plus the optional stream extra (confluent-kafka, redis)
	$(BIN)/python -m pip install -r requirements-stream.lock

lock:  ## Re-pin requirements.lock and the tracking, rag, agent and stream locks (needs uv)
	uv pip compile pyproject.toml --extra dev --universal --python-version 3.12 -o requirements.lock
	uv pip compile pyproject.toml --extra dev --extra tracking --universal --python-version 3.12 \
		-o requirements-tracking.lock
	uv pip compile pyproject.toml --extra dev --extra rag --universal --python-version 3.12 \
		-c requirements.lock --index-url https://pypi.org/simple --extra-index-url https://download.pytorch.org/whl/cpu \
		--index-strategy unsafe-best-match --emit-index-url -o requirements-rag.lock
	uv pip compile pyproject.toml --extra dev --extra agent --universal --python-version 3.12 \
		-c requirements.lock -o requirements-agent.lock
	uv pip compile pyproject.toml --extra dev --extra stream --universal --python-version 3.12 \
		-c requirements.lock -o requirements-stream.lock

lint:  ## Ruff lint + format check
	$(BIN)/ruff check .
	$(BIN)/ruff format --check .

format:  ## Auto-fix lint issues and format
	$(BIN)/ruff check --fix .
	$(BIN)/ruff format .

typecheck:  ## mypy (strict) on src/sentinelgraph
	$(BIN)/mypy

test:  ## Tests with coverage (fails under 80%)
	$(BIN)/pytest --cov --cov-report=term --cov-report=xml --cov-fail-under=80

check: lint typecheck test  ## Everything CI runs

run-synthetic:  ## Demo pipeline on the synthetic fixture
	$(CLI) run --synthetic

synthetic:  ## Regenerate the synthetic fixture
	$(CLI) make-synthetic

ingest:  ## LANL logs in data/raw -> day-partitioned Parquet in data/parquet
	$(CLI) ingest

ingest-synthetic:  ## Ingest the synthetic fixture instead (no LANL data needed)
	$(CLI) ingest --synthetic --overwrite

profile:  ## Data profile of ingested data -> results/data/
	$(CLI) profile

features:  ## Build user-day features for the evaluation days -> data/features/
	$(CLI) build-features

train:  ## Phase 11 (saved detectors for the API)
	$(CLI) train

evaluate:  ## Baseline comparison on held-out days -> results/evaluation/
	$(CLI) evaluate

evaluate-synthetic:  ## The same harness on the synthetic fixture (no LANL data needed)
	$(CLI) evaluate --synthetic

ablate:  ## Feature-family ablation on held-out days -> results/ablation/
	$(CLI) ablate

ablate-synthetic:  ## The same ablation on the synthetic fixture
	$(CLI) ablate --synthetic

graph:  ## Build graphs, graph features and the learned link model -> data/graph/
	$(CLI) build-graph

graph-evaluate:  ## Graph vs tabular detection and ensembles -> results/graph/
	$(CLI) graph-evaluate

attack-paths:  ## Attack paths for users flagged by the graph detector -> results/graph/
	$(CLI) attack-paths

attack-paths-learned:  ## The same, flagged and drawn with the learned link model
	$(CLI) attack-paths --model learned

detectors:  ## Phase 6 detector suite + validation-weighted ensemble; logs to MLflow if installed
	$(CLI) detectors

detectors-synthetic:  ## The detector suite on the synthetic fixture
	$(CLI) detectors --synthetic

explain:  ## Phase 7: explained alerts, global view and sanity checks
	$(CLI) explain

explain-synthetic:  ## The same on the synthetic fixture (with the planted-attacker check)
	$(CLI) explain --synthetic

graph-synthetic:  ## Graph comparison and attack paths on the synthetic fixture
	$(CLI) graph-evaluate --synthetic
	$(CLI) attack-paths --synthetic
	$(CLI) attack-paths --synthetic --model learned

attack-ingest:  ## Download ATT&CK Enterprise (attack.version) and chunk it -> data/attack/
	$(CLI) attack-ingest

attack-evaluate:  ## Recall@5 and MRR of BM25 / dense / hybrid / + reranker -> results/attack/
	$(CLI) attack-evaluate

attack-fixture:  ## BM25 retrieval on the small STIX fixture (no download, no models)
	$(CLI) attack-ingest --source tests/fixtures/attack_mini.json --attack-dir results/attack_fixture
	$(CLI) attack-search "network logons to many new remote hosts" --mode bm25 \
		--attack-dir results/attack_fixture

agent-evaluate:  ## Incident reports for every test alert + labelling sheet -> results/agent/
	$(CLI) agent-evaluate

stream-evaluate:  ## Replay the test window through the in-process streaming scorer -> results/stream/
	$(CLI) stream-evaluate

stream-synthetic:  ## The same on the synthetic fixture -> results/stream_synthetic/
	$(CLI) stream-evaluate --synthetic --output-dir results/stream_synthetic

stream-up:  ## Start Redpanda and Redis (docker compose)
	docker compose up -d redpanda redis

stream-down:  ## Stop the docker compose services
	docker compose down

stream:  ## Kafka scorer: warm up, consume auth-events, publish alerts (needs stream-up, setup-stream)
	$(CLI) stream --checkpoint redis

stream-produce:  ## Replay the streamed days to Redpanda at stream.speedup (needs stream-up, setup-stream)
	$(CLI) stream-produce

agent-synthetic:  ## Incident reports on the synthetic fixture, offline template -> results/agent_synthetic/
	$(CLI) attack-ingest --source tests/fixtures/attack_mini.json --attack-dir results/attack_fixture
	$(CLI) agent-evaluate --synthetic --provider template --attack-dir results/attack_fixture \
		--output-dir results/agent_synthetic

agent-labels:  ## Score the human labels in eval/reports_to_label.csv
	$(CLI) agent-score-labels

serve:  ## Phase 11
	$(CLI) serve

dashboard:  ## Phase 11
	@echo "The Streamlit dashboard arrives in Phase 11." && exit 2

clean:  ## Remove caches and build artefacts (keeps .venv and data)
	rm -rf .pytest_cache .ruff_cache .mypy_cache .coverage coverage.xml htmlcov build dist src/*.egg-info
	find . -name __pycache__ -type d -prune -not -path './$(VENV)/*' -exec rm -rf {} +
