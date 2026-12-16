# SentinelGraph

**Authentication-log threat detection for enterprise networks.**

SentinelGraph analyses Windows-style authentication events and finds compromised or
misbehaving accounts in two complementary ways:

1. **Rule-based alerts.** These are transparent threshold rules, such as excessive failed
   logins, with CRITICAL, HIGH and MEDIUM severity.
2. **Behavioural anomaly detection.** An Isolation Forest is trained on per-user behaviour
   features, such as lateral spread, failure rate, authentication diversity and
   cross-account use. It ranks every user by how unusual they are.

Detections are then scored against **red-team ground truth**, so you can measure how well
each approach works instead of guessing.

It is built around the
[LANL *Comprehensive, Multi-Source Cyber-Security Events*](https://csr.lanl.gov/data/cyber1/)
dataset. It also ships with a small synthetic dataset in the same format, so it runs
out of the box.

---

## Quick start

```bash
git clone https://github.com/jarvis-tony-arch/SentinelGraph.git
cd SentinelGraph
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python -m src.pipeline --sample
```

The last command runs the full pipeline on the bundled synthetic data, prints a security
report and writes results to `data/processed/`.

Example output (abridged):

```
Rule-based alerts (8)
----------------------------------------------------------------
  [CRITICAL] U212@DOM1                       60 failed logins
  [CRITICAL] U101@DOM1                       48 failed logins
  ...
  [CRITICAL] U151@DOM1                       31 failed logins   <- benign but noisy user
  [MEDIUM  ] U40@DOM1                         8 failed logins

ML anomalies - Isolation Forest (6)
----------------------------------------------------------------
source_user  anomaly_score  failed_events  unique_destination_computers
  U250@DOM1       0.776434             38                            46
  U289@DOM1       0.766593             31                            31
  ...

Evaluation against red-team ground truth
----------------------------------------------------------------
  redteam_users_observed                    5
  precision                            0.8333
  recall                               1.0000
  roc_auc                              1.0000
```

The noisy user `U151` trips the failed-login rule but is *not* flagged by the model,
because the rest of its behaviour is normal. This difference is the reason for combining
both approaches.

> **Note:** the synthetic data is designed so that the attacks are easy to find. It
> demonstrates the pipeline and is used in tests. It is **not** a benchmark. Results on
> the real LANL data are much harder and more meaningful.

## Using the real LANL dataset

1. Download `auth.txt.gz` and `redteam.txt.gz` from <https://csr.lanl.gov/data/cyber1/>.
2. Place them in `data/raw/`. This folder is git-ignored. See [`data/README.md`](data/README.md).
3. Run on a slice of the data. The full auth log has about 1 billion events:

```bash
python -m src.pipeline --nrows 5000000
```

Red-team activity in LANL starts about 150,000 seconds (around 1.7 days) into the dataset.
Small `--nrows` values may therefore contain no compromised accounts. When that happens,
the evaluation reports `redteam_users_observed = 0`.

## Command-line options

| Option | Description |
| --- | --- |
| `--sample` | Use the bundled synthetic dataset in `data/sample/` |
| `--auth-file PATH` | Authentication log (plain or compressed). Default: `data/raw/auth.txt.gz` |
| `--redteam-file PATH` | Red-team ground truth. Default: `data/raw/redteam.txt.gz` |
| `--no-eval` | Skip evaluation against red-team data |
| `--nrows N` | Read only the first N events |
| `--contamination F` | Expected anomaly proportion for the Isolation Forest (default `0.02`) |
| `--threshold N` | Failed logins needed to raise an alert (default `5`) |
| `--include-machine-accounts` | Keep computer (`C123$`) and `ANONYMOUS LOGON` accounts |
| `--output-dir PATH` | Where results are written (default `data/processed/`) |
| `--no-save` | Print the report only |
| `-v`, `--verbose` | Debug logging |

Installing the package with `pip install -e .` also provides a `sentinelgraph` command.

## Outputs

| File | Contents |
| --- | --- |
| `report.txt` | The human-readable security report |
| `summary.json` | Dataset statistics (event counts, top users and computers, and so on) |
| `alerts.json` | Rule-based alerts with severity |
| `user_scores.csv` | All user features plus `anomaly_score` and `is_anomaly`, ranked |
| `anomalies.csv` | Only the users flagged by the model |
| `evaluation.json` | Precision, recall, F1, ROC-AUC, average precision and detected/missed users |
| `isolation_forest.joblib` | The trained model pipeline. Reload it with `src.models.anomaly_detector.load_model` |

## How it works

```
auth.txt.gz ──► parser ──► machine-account filter ──┬──► rule engine ────────► alerts
                                                    │
                                                    └──► user features ──► Isolation Forest ──► ranked anomalies
                                                                                     │
redteam.txt.gz ─────────────────────────────────────────────────────────► evaluation ◄┘
```

### User features

| Feature | Why it matters |
| --- | --- |
| `total_events`, `success_events`, `failed_events` | Activity volume |
| `failure_rate` | Password guessing, stale credentials |
| `unique_source_computers` | Credentials used from many machines |
| `unique_destination_computers` | **Lateral movement** |
| `unique_authentication_types`, `unique_logon_types` | Unusual protocols, such as an NTLM fallback |
| `cross_user_events` | Authenticating as a *different* account (credential theft) |
| `active_time_span` | How long the account was active in the window |
| `risk_score` | Weighted heuristic for analysts. It is not used by the model |

The model is a scikit-learn `Pipeline` of `log1p` → `StandardScaler` → `IsolationForest`.
The log transform stops a few very busy accounts from dominating the heavy-tailed count
features.

## Project structure

```
SentinelGraph/
├── src/
│   ├── config/settings.py         # paths, schemas, thresholds, model settings
│   ├── parser/auth_parser.py      # load/validate auth and red-team logs
│   ├── features/user_features.py  # per-user behavioural features
│   ├── detection/rules.py         # threshold-based alerts
│   ├── models/anomaly_detector.py # Isolation Forest train/score/save/load
│   ├── evaluation/metrics.py      # metrics against red-team ground truth
│   ├── reporting/summary.py       # dataset statistics and text report
│   ├── utils/logging_utils.py
│   └── pipeline.py                # orchestration and CLI
├── scripts/generate_sample_data.py
├── tests/                         # pytest suite
├── data/
│   ├── raw/        # LANL files (git-ignored)
│   ├── sample/     # synthetic sample dataset
│   └── processed/  # pipeline outputs (git-ignored)
└── notebooks/
```

## Development

```bash
pip install -r requirements-dev.txt
pytest --cov=src          # run the test suite
ruff check . && ruff format --check .
python scripts/generate_sample_data.py   # regenerate the (deterministic) sample data
```

CI runs linting, tests on Python 3.10, 3.12 and 3.13, and a smoke run of the pipeline on
every push and pull request.

## Roadmap

- Graph-based features from the user-computer authentication graph, such as degree,
  PageRank and new-edge detection
- Time-windowed (for example, daily) scoring instead of a single aggregate per user
- Chunked streaming over the full billion-event auth log
- Additional LANL sources (`proc`, `flows`, `dns`)

## Dataset citation

A. D. Kent, "Comprehensive, Multi-Source Cyber-Security Events," Los Alamos National
Laboratory, 2015. doi:10.17021/1179829
