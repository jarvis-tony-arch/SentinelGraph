# Changelog

All notable changes are listed here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and versions follow
[Semantic Versioning](https://semver.org/).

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
