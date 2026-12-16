"""Central configuration for SentinelGraph.

All paths, column schemas and tunable thresholds live here so that the rest of
the code base never hard-codes them.
"""

from pathlib import Path

# --------------------------------------------------------------------------- #
# Paths
# --------------------------------------------------------------------------- #
PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
SAMPLE_DATA_DIR = DATA_DIR / "sample"

# LANL "Comprehensive, Multi-Source Cyber-Security Events" dataset files
AUTH_LOG_FILE = RAW_DATA_DIR / "auth.txt.gz"
REDTEAM_FILE = RAW_DATA_DIR / "redteam.txt.gz"

# Small synthetic dataset shipped with the repository (same schema as LANL)
SAMPLE_AUTH_FILE = SAMPLE_DATA_DIR / "auth_sample.txt.gz"
SAMPLE_REDTEAM_FILE = SAMPLE_DATA_DIR / "redteam_sample.txt.gz"

# --------------------------------------------------------------------------- #
# Schemas
# --------------------------------------------------------------------------- #
AUTH_COLUMNS = [
    "timestamp",
    "source_user",
    "destination_user",
    "source_computer",
    "destination_computer",
    "authentication_type",
    "logon_type",
    "authentication_orientation",
    "status",
]

REDTEAM_COLUMNS = [
    "timestamp",
    "user",
    "source_computer",
    "destination_computer",
]

STATUS_SUCCESS = "Success"
STATUS_FAIL = "Fail"

# --------------------------------------------------------------------------- #
# Rule-based detection
# --------------------------------------------------------------------------- #
# Minimum failed logins before a user raises an alert, and the severity bands.
FAILED_LOGIN_THRESHOLD = 5
SEVERITY_THRESHOLDS = {
    "CRITICAL": 20,
    "HIGH": 10,
    "MEDIUM": FAILED_LOGIN_THRESHOLD,
}

# --------------------------------------------------------------------------- #
# Feature engineering
# --------------------------------------------------------------------------- #
# Weights for the heuristic (human-readable) risk score.
RISK_WEIGHTS = {
    "failed_events": 5.0,
    "failure_rate": 2.0,
    "unique_source_computers": 3.0,
}

# Features fed to the machine-learning model.
MODEL_FEATURES = [
    "total_events",
    "success_events",
    "failed_events",
    "failure_rate",
    "unique_source_computers",
    "unique_destination_computers",
    "unique_authentication_types",
    "unique_logon_types",
    "cross_user_events",
    "active_time_span",
]

# --------------------------------------------------------------------------- #
# Model
# --------------------------------------------------------------------------- #
CONTAMINATION = 0.02
RANDOM_STATE = 42
N_ESTIMATORS = 200
