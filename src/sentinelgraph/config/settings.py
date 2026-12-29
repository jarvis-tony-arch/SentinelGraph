"""Typed configuration for SentinelGraph.

Design choice: configuration lives in three layers, lowest priority first:

1. defaults declared on the pydantic models below,
2. a YAML file (``configs/default.yaml`` unless another is given),
3. environment variables such as ``SENTINELGRAPH_MODEL__CONTAMINATION=0.05``
   (``__`` separates nested sections).

Pydantic validates every value, so a typo or out-of-range number fails at
start-up rather than halfway through a multi-hour run. Fixed facts about the
data (column schemas) are module constants, not configuration, because changing
them would break parsing rather than tune behaviour.
"""

from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator
from pydantic_settings import BaseSettings, PydanticBaseSettingsSource, SettingsConfigDict

# --------------------------------------------------------------------------- #
# Fixed locations and schemas
# --------------------------------------------------------------------------- #
PROJECT_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_CONFIG_FILE = PROJECT_ROOT / "configs" / "default.yaml"
FIXTURES_DIR = PROJECT_ROOT / "tests" / "fixtures"
SYNTHETIC_AUTH_FILE = FIXTURES_DIR / "auth_synthetic.txt.gz"
SYNTHETIC_REDTEAM_FILE = FIXTURES_DIR / "redteam_synthetic.txt.gz"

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
REDTEAM_COLUMNS = ["timestamp", "user", "source_computer", "destination_computer"]

STATUS_SUCCESS = "Success"
STATUS_FAIL = "Fail"

DEFAULT_MODEL_FEATURES = [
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
# Config sections
# --------------------------------------------------------------------------- #
class _Section(BaseModel):
    # forbid: unknown keys in YAML are errors, not silently ignored typos.
    # validate_assignment: CLI overrides are validated too.
    model_config = ConfigDict(extra="forbid", validate_assignment=True)


class PathsConfig(_Section):
    """Input and output locations. Relative paths resolve against the repo root."""

    # validate_default: also run the path resolver on the default values.
    model_config = ConfigDict(extra="forbid", validate_assignment=True, validate_default=True)

    raw_dir: Path = Path("data/raw")
    processed_dir: Path = Path("data/processed")
    auth_file: Path = Path("data/raw/auth.txt.gz")
    redteam_file: Path = Path("data/raw/redteam.txt.gz")
    parquet_dir: Path = Path("data/parquet")
    results_dir: Path = Path("results")
    features_dir: Path = Path("data/features")
    graph_dir: Path = Path("data/graph")
    attack_dir: Path = Path("data/attack")

    @field_validator("*", mode="after")
    @classmethod
    def _resolve(cls, value: Path) -> Path:
        return value if value.is_absolute() else PROJECT_ROOT / value


class DataConfig(_Section):
    nrows: int | None = Field(default=None, gt=0)
    include_machine_accounts: bool = False


class IngestConfig(_Section):
    """Chunked ingest of raw logs into day-partitioned Parquet."""

    # Megabytes of text per block (~65 MB is about 1M LANL rows). Peak memory
    # grows about 65x the block size on real LANL data: 8 MB measured 677 MB
    # peak and was also the fastest; 64 MB measured 4.1 GB.
    block_size_mb: int = Field(default=8, ge=1, le=1024)
    compression: Literal["zstd", "snappy", "gzip", "none"] = "zstd"
    # Inclusive day range to keep (day = timestamp // 86400). None = no limit.
    start_day: int | None = Field(default=None, ge=0)
    end_day: int | None = Field(default=None, ge=0)
    # How many rejected rows to save for inspection.
    max_reject_samples: int = Field(default=1000, ge=0)

    @model_validator(mode="after")
    def _ordered_days(self) -> "IngestConfig":
        if (
            self.start_day is not None
            and self.end_day is not None
            and self.start_day > self.end_day
        ):
            raise ValueError("ingest.start_day must not be after ingest.end_day")
        return self


class AccountsConfig(_Section):
    """How account names are classified (see sentinelgraph.ingest.accounts)."""

    user_pattern: str = r"^U\d+$"
    system_accounts: list[str] = Field(
        default_factory=lambda: ["SYSTEM", "LOCAL SERVICE", "NETWORK SERVICE"]
    )


class RulesConfig(_Section):
    failed_login_threshold: int = Field(default=5, ge=1)
    severity_thresholds: dict[str, int] = Field(
        default_factory=lambda: {"CRITICAL": 20, "HIGH": 10, "MEDIUM": 5}
    )


class FeaturesConfig(_Section):
    # Weights of the analyst-facing heuristic risk score (not used by the model).
    risk_weights: dict[str, float] = Field(
        default_factory=lambda: {
            "failed_events": 5.0,
            "failure_rate": 2.0,
            "unique_source_computers": 3.0,
        }
    )
    # User-day features (Phase 4, sentinelgraph.features.daily).
    bucket_seconds: int = Field(default=600, ge=360, le=3600)  # burst window
    rare_host_max_users: int = Field(default=2, ge=0)  # "rare": at most this many past users
    off_hours_min_share: float = Field(default=0.02, ge=0, lt=1)  # hour share counted as usual
    night_hours: int = Field(default=8, ge=0, le=23)  # quietest hours (from history) = night
    # Day-of-week (day % 7) of weekend days. LANL gives no dates; days 3-4, 10-11,
    # ... have half the active accounts (see docs/DATA_CARD.md).
    weekend_days: list[int] = Field(default_factory=lambda: [3, 4])
    z_std_floor: float = Field(default=1.0, gt=0)  # avoids huge z-scores for steady users

    @field_validator("weekend_days")
    @classmethod
    def _day_of_week(cls, value: list[int]) -> list[int]:
        if any(not 0 <= d <= 6 for d in value):
            raise ValueError("weekend_days must be values of day % 7 (0-6)")
        return value


class GraphConfig(_Section):
    """Graph construction and the link-anomaly model (Phase 5)."""

    # Louvain communities are recomputed from earlier days every N days.
    community_refresh_days: int = Field(default=7, ge=1)
    louvain_resolution: float = Field(default=1.0, gt=0)
    pagerank_damping: float = Field(default=0.85, gt=0, lt=1)
    # Hosts in the top share by degree are hubs (e.g. domain controllers). They
    # do not count as stepping stones for 2-hop reach, or everything is 2 hops away.
    hub_share: float = Field(default=0.01, ge=0, lt=1)
    # Smoothing for the community term of the link-anomaly score.
    community_alpha: float = Field(default=1.0, gt=0)
    # Attack paths: a new edge is anomalous if its surprise is at least this
    # quantile of all new-edge surprises before the reported split (no labels).
    path_edge_quantile: float = Field(default=0.9, gt=0, lt=1)
    path_max_edges: int = Field(default=25, ge=1)


class LinkModelConfig(_Section):
    """Learned link-prediction model: node2vec embeddings + logistic scorer (Phase 5).

    Fitted on the fit window only, self-supervised on its edges, never on labels.
    """

    embedding_dim: int = Field(default=32, ge=2)
    walks_per_node: int = Field(default=10, ge=1)
    walk_length: int = Field(default=30, ge=2)
    window: int = Field(default=5, ge=1)
    # node2vec return (p) and in-out (q) parameters; q < 1 favours walking
    # outward, so embeddings reflect which part of the network a node is in.
    p: float = Field(default=1.0, gt=0)
    q: float = Field(default=0.5, gt=0)
    epochs: int = Field(default=5, ge=1)
    # With a one-day fit window, this share of its user-host pairs is held out
    # of the embedding graph to train the scorer.
    holdout_share: float = Field(default=0.2, gt=0, lt=1)
    seed: int = 0


class ModelConfig(_Section):
    contamination: float = Field(default=0.02, gt=0, le=0.5)
    n_estimators: int = Field(default=200, ge=1)
    random_state: int = 42
    features: list[str] = Field(default_factory=lambda: list(DEFAULT_MODEL_FEATURES))

    @model_validator(mode="after")
    def _known_features(self) -> "ModelConfig":
        unknown = set(self.features) - set(DEFAULT_MODEL_FEATURES)
        if unknown:
            raise ValueError(f"Unknown model features: {sorted(unknown)}")
        return self


SPLIT_NAMES = ("fit", "validate", "test")
# The synthetic fixture covers days 0-2: one day per split.
SYNTHETIC_SPLITS: dict[str, tuple[int, int]] = {"fit": (0, 0), "validate": (1, 1), "test": (2, 2)}


class EvaluationConfig(_Section):
    """Time-split evaluation harness (Phase 3). Days are inclusive ``[first, last]``."""

    # Fit / validate / test windows by day (docs/DESIGN.md, Phase 2).
    splits: dict[str, tuple[int, int]] = Field(
        default_factory=lambda: {"fit": (0, 7), "validate": (8, 14), "test": (15, 29)}
    )
    # Account types scored (an entry of sentinelgraph.ingest.accounts.POLICIES).
    population: Literal["all_accounts", "exclude_machine_anonymous", "users_only"] = "users_only"
    # Analyst alert budgets: alerts per day.
    budgets: list[int] = Field(default_factory=lambda: [10, 25, 50], min_length=1)
    # Seeds for stochastic methods (and for random tie-breaking in top-K).
    seeds: list[int] = Field(default_factory=lambda: [0, 1, 2, 3, 4], min_length=1)
    bootstrap_samples: int = Field(default=1000, ge=0)
    bootstrap_seed: int = 0
    confidence: float = Field(default=0.95, gt=0, lt=1)

    @model_validator(mode="after")
    def _valid_splits(self) -> "EvaluationConfig":
        if set(self.splits) != set(SPLIT_NAMES):
            raise ValueError(f"splits must define exactly {list(SPLIT_NAMES)}")
        previous_last = -1
        for name in SPLIT_NAMES:
            first, last = self.splits[name]
            if first < 0 or last < first:
                raise ValueError(f"split {name!r} must satisfy 0 <= first <= last")
            if first <= previous_last:
                raise ValueError(f"split {name!r} must start after the previous split ends")
            previous_last = last
        if any(k < 1 for k in self.budgets):
            raise ValueError("budgets must be positive")
        return self


class DetectorsConfig(_Section):
    """Phase 6 detector suite and its validation-weighted ensemble."""

    lof_neighbors: int = Field(default=20, ge=1)
    # LOF and the autoencoder fit on at most this many fit-window rows (a
    # seeded sample); LOF's neighbour search grows with it.
    max_fit_rows: int = Field(default=20000, ge=100)
    autoencoder_hidden: list[int] = Field(default_factory=lambda: [16, 4, 16])
    autoencoder_max_iter: int = Field(default=200, ge=1)
    # Ensemble weights: each member's weight comes from this grid, chosen by
    # mean validation PR-AUC over seeds. At least ``ensemble_min_members`` > 0.
    ensemble_weight_grid: list[float] = Field(default_factory=lambda: [0.0, 1.0, 2.0])
    ensemble_min_members: int = Field(default=2, ge=2)


class ExplainConfig(_Section):
    """Phase 7 alert explanations."""

    detector: Literal["ecod", "copod"] = "ecod"  # additive, so attributions are exact
    top_reasons: int = Field(default=5, ge=1)
    history_days: int = Field(default=30, ge=1)  # the user's own baseline: earlier days only
    min_history_days: int = Field(default=3, ge=1)  # fewer: no "N times the user's median"
    report_alerts: int = Field(default=20, ge=1)  # highest-scored alerts written out per split
    deletion_draws: int = Field(default=5, ge=1)  # random-feature draws in the deletion check


class AttackConfig(_Section):
    """Phase 8 retrieval over MITRE ATT&CK Enterprise."""

    # validate_default: also resolve the default gold_file against the repo root.
    model_config = ConfigDict(extra="forbid", validate_assignment=True, validate_default=True)

    version: str = "20.2"  # ATT&CK release (a mitre/cti tag), recorded with every result
    url: str = (
        "https://raw.githubusercontent.com/mitre/cti/ATT%26CK-v{version}/"
        "enterprise-attack/enterprise-attack.json"
    )
    sha256: str | None = "82ad877c34aa191782b1792af212b0efdd01c6bbe3d11fb570ad6765138bec49"
    chunk_words: int = Field(default=120, ge=20)  # all-MiniLM-L6-v2 reads 256 word pieces
    chunk_overlap: int = Field(default=30, ge=0)
    embedder: str = "sentence-transformers/all-MiniLM-L6-v2"
    embedder_revision: str = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"
    reranker: str = "cross-encoder/ms-marco-MiniLM-L6-v2"
    reranker_revision: str = "233902d25c440f23af6f7d6e94d2946bac0bee0a"
    batch_size: int = Field(default=64, ge=1)
    use_hf_token: bool = False  # both models are public: ignore a stored (maybe expired) login
    bm25_k1: float = Field(default=1.5, gt=0)
    bm25_b: float = Field(default=0.75, ge=0, le=1)
    rrf_k: int = Field(default=60, ge=1)  # reciprocal rank fusion constant (Cormack et al.)
    candidates: int = Field(default=100, ge=1)  # techniques per retriever fed to fusion
    rerank_candidates: int = Field(default=30, ge=1)  # fused techniques the reranker reorders
    top_k: int = Field(default=5, ge=1)
    gold_file: Path = Path("eval/attack_gold.yaml")
    bootstrap_resamples: int = Field(default=1000, ge=100)
    seed: int = 0

    @field_validator("gold_file", mode="after")
    @classmethod
    def _resolve(cls, value: Path) -> Path:
        return value if value.is_absolute() else PROJECT_ROOT / value

    @model_validator(mode="after")
    def _overlap_below_chunk(self) -> "AttackConfig":
        if self.chunk_overlap >= self.chunk_words:
            raise ValueError("attack.chunk_overlap must be smaller than attack.chunk_words")
        return self


# Per-million-token list prices in USD (input, output) as published by each
# provider in December 2026. Used only to estimate the cost of a report; check
# the provider's pricing page before relying on them. A model missing here gets
# no cost estimate rather than a guessed one.
DEFAULT_PRICES: dict[str, tuple[float, float]] = {
    "claude-opus-5-6": (4.0, 20.0),
    "claude-opus-4-8": (5.0, 25.0),
    "claude-sonnet-5-6": (2.0, 10.0),
    "claude-haiku-5-5": (0.1, 0.5),
}


class AgentConfig(_Section):
    """Phase 9 investigation agent. Choose the provider with environment variables,
    e.g. ``SENTINELGRAPH_AGENT__PROVIDER=anthropic`` (keys come from the provider's
    own variables: ``ANTHROPIC_API_KEY``, ``OPENAI_API_KEY``)."""

    model_config = ConfigDict(extra="forbid", validate_assignment=True, validate_default=True)

    provider: Literal["template", "anthropic", "openai", "ollama"] = "template"
    model: str | None = None  # None: claude-opus-5-6 for anthropic; required for openai/ollama
    base_url: str | None = None  # None: the provider's default (ollama: localhost:11434/v1)
    effort: Literal["low", "medium", "high", "xhigh", "max"] = "medium"  # anthropic only
    anthropic_fallbacks: bool = True  # server-side fallback to another model on a refusal
    max_tokens: int = Field(default=16000, ge=256)
    max_turns: int = Field(default=12, ge=2)  # model calls per attempt
    max_attempts: int = Field(default=3, ge=1)  # 1 + regenerations after a failed check
    timeout_seconds: float = Field(default=300.0, gt=0)
    timeline_limit: int = Field(default=60, ge=5)  # event rows (or groups) per timeline call
    timeline_max_days: int = Field(default=3, ge=1)
    search_mode: Literal["bm25", "dense", "hybrid", "hybrid_rerank"] = "hybrid_rerank"
    search_k: int = Field(default=5, ge=1)
    weak_tail_share: float = Field(default=0.01, gt=0, lt=1)  # see agent/tools.py: signal
    label_sample: int = Field(default=30, ge=1)
    label_file: Path = Path("eval/reports_to_label.csv")
    seed: int = 0
    prices: dict[str, tuple[float, float]] = Field(default_factory=lambda: dict(DEFAULT_PRICES))

    @field_validator("label_file", mode="after")
    @classmethod
    def _resolve(cls, value: Path) -> Path:
        return value if value.is_absolute() else PROJECT_ROOT / value

    def resolved_model(self) -> str:
        """The model name to call; raises if the provider needs one and none is set."""
        if self.model:
            return self.model
        if self.provider == "anthropic":
            return "claude-opus-5-6"
        if self.provider == "template":
            return "template"
        raise ValueError(
            f"agent.model is required for provider {self.provider!r} "
            "(e.g. SENTINELGRAPH_AGENT__MODEL=...)"
        )


class StreamConfig(_Section):
    """Phase 10 streaming detection: replay, incremental scoring, alerts."""

    model_config = ConfigDict(extra="forbid", validate_assignment=True, validate_default=True)

    broker: Literal["memory", "kafka"] = "memory"  # memory: in-process, for tests and benchmarks
    bootstrap_servers: str = "localhost:19092"  # Redpanda in docker-compose
    events_topic: str = "auth-events"
    alerts_topic: str = "alerts"
    group_id: str = "sentinelgraph-scorer"
    batch_events: int = Field(default=5000, ge=1)  # events per message
    speedup: float = Field(default=1000.0, ge=0)  # event time / wall time; 0: as fast as possible
    start_day: int | None = None  # null: first test day (earlier days warm up the state)
    end_day: int | None = None  # null: last test day
    alerts_per_day: int = Field(default=50, ge=1)  # thresholds: this many per validation day
    # Partial days are scored by a detector fitted on fit-window days cut at the
    # same time of day; these are the cuts (hours), plus the full day.
    snapshot_hours: list[float] = Field(
        default_factory=lambda: [1.0, 2.0, 4.0, 6.0, 9.0, 12.0, 15.0, 18.0, 21.0]
    )
    max_hops_per_alert: int = Field(default=5, ge=0)
    checkpoint: Literal["none", "file", "redis"] = "file"  # snapshot at each day boundary
    checkpoint_dir: Path = Path("data/stream")
    redis_url: str = "redis://localhost:6379/0"
    redis_prefix: str = "sentinelgraph:checkpoint"
    poll_timeout_seconds: float = Field(default=1.0, gt=0)
    idle_timeout_seconds: float = Field(default=600.0, gt=0)  # scorer stops after this long idle

    @field_validator("checkpoint_dir", mode="after")
    @classmethod
    def _resolve(cls, value: Path) -> Path:
        return value if value.is_absolute() else PROJECT_ROOT / value

    @field_validator("snapshot_hours", mode="after")
    @classmethod
    def _cuts(cls, value: list[float]) -> list[float]:
        if any(not 0 < h < 24 for h in value) or sorted(set(value)) != value:
            raise ValueError("snapshot_hours must be increasing, each between 0 and 24")
        return value


class TrackingConfig(_Section):
    """MLflow tracking; used only when the optional ``tracking`` extra is installed."""

    enabled: bool = True
    uri: str = "sqlite:///mlflow.db"
    experiment: str = "sentinelgraph"


class LoggingConfig(_Section):
    level: Literal["DEBUG", "INFO", "WARNING", "ERROR"] = "INFO"
    format: Literal["text", "json"] = "text"


class Settings(BaseSettings):
    """Root configuration object passed through the whole pipeline."""

    model_config = SettingsConfigDict(
        env_prefix="SENTINELGRAPH_",
        env_nested_delimiter="__",
        extra="forbid",
        validate_assignment=True,
    )

    paths: PathsConfig = Field(default_factory=PathsConfig)
    data: DataConfig = Field(default_factory=DataConfig)
    ingest: IngestConfig = Field(default_factory=IngestConfig)
    accounts: AccountsConfig = Field(default_factory=AccountsConfig)
    rules: RulesConfig = Field(default_factory=RulesConfig)
    features: FeaturesConfig = Field(default_factory=FeaturesConfig)
    model: ModelConfig = Field(default_factory=ModelConfig)
    evaluation: EvaluationConfig = Field(default_factory=EvaluationConfig)
    graph: GraphConfig = Field(default_factory=GraphConfig)
    link_model: LinkModelConfig = Field(default_factory=LinkModelConfig)
    detectors: DetectorsConfig = Field(default_factory=DetectorsConfig)
    tracking: TrackingConfig = Field(default_factory=TrackingConfig)
    explain: ExplainConfig = Field(default_factory=ExplainConfig)
    attack: AttackConfig = Field(default_factory=AttackConfig)
    agent: AgentConfig = Field(default_factory=AgentConfig)
    stream: StreamConfig = Field(default_factory=StreamConfig)
    logging: LoggingConfig = Field(default_factory=LoggingConfig)

    @classmethod
    def settings_customise_sources(
        cls,
        settings_cls: type[BaseSettings],
        init_settings: PydanticBaseSettingsSource,
        env_settings: PydanticBaseSettingsSource,
        dotenv_settings: PydanticBaseSettingsSource,
        file_secret_settings: PydanticBaseSettingsSource,
    ) -> tuple[PydanticBaseSettingsSource, ...]:
        # Environment variables beat the YAML values passed in as init kwargs.
        return (env_settings, init_settings)


def load_settings(config_file: Path | None = None) -> Settings:
    """Build :class:`Settings` from a YAML file plus environment overrides.

    Args:
        config_file: YAML file to read. Defaults to ``configs/default.yaml`` if
            it exists; otherwise only code defaults and env vars are used.
    """
    path = Path(config_file) if config_file is not None else DEFAULT_CONFIG_FILE
    data: dict[str, Any] = {}
    if config_file is not None and not path.is_file():
        raise FileNotFoundError(f"Config file not found: {path}")
    if path.is_file():
        loaded = yaml.safe_load(path.read_text(encoding="utf-8"))
        if loaded is not None and not isinstance(loaded, dict):
            raise ValueError(f"Config file must contain a mapping: {path}")
        data = loaded or {}
    return Settings(**data)
