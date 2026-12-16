"""Command-line interface: ``sentinelgraph <command>``.

Design choice: Typer builds the CLI from type hints, so options are validated
and ``--help`` is generated for free. Every Makefile target calls one of these
commands, which keeps everything usable on machines without ``make``
(e.g. Windows).

Commands for later phases already exist so the interface is stable, but they
exit with code 2 and say which phase delivers them. They never pretend to work.
"""

from pathlib import Path
from typing import Annotated

import typer

from sentinelgraph import __version__
from sentinelgraph.config.settings import (
    FIXTURES_DIR,
    SYNTHETIC_AUTH_FILE,
    SYNTHETIC_REDTEAM_FILE,
    Settings,
    load_settings,
)
from sentinelgraph.utils.logging_utils import get_logger, setup_logging

logger = get_logger(__name__)

app = typer.Typer(
    name="sentinelgraph",
    help="Graph-based insider-threat and lateral-movement detection on LANL auth logs.",
    no_args_is_help=True,
    add_completion=False,
)

ConfigOption = Annotated[
    Path | None,
    typer.Option("--config", "-c", help="YAML config file (default: configs/default.yaml)."),
]
VerboseOption = Annotated[bool, typer.Option("--verbose", "-v", help="Debug logging.")]
JsonLogsOption = Annotated[bool, typer.Option("--json-logs", help="Log one JSON object per line.")]


def _init(config: Path | None, verbose: bool, json_logs: bool) -> Settings:
    settings = load_settings(config)
    if verbose:
        settings.logging.level = "DEBUG"
    if json_logs:
        settings.logging.format = "json"
    setup_logging(settings.logging.level, settings.logging.format)
    return settings


def _version_callback(value: bool) -> None:
    if value:
        typer.echo(f"sentinelgraph {__version__}")
        raise typer.Exit()


@app.callback()
def main(
    version: Annotated[
        bool,
        typer.Option("--version", callback=_version_callback, is_eager=True, help="Show version."),
    ] = False,
) -> None:
    """SentinelGraph command-line interface."""


@app.command()
def run(
    config: ConfigOption = None,
    synthetic: Annotated[
        bool, typer.Option("--synthetic", help="Use the synthetic data in tests/fixtures/.")
    ] = False,
    auth_file: Annotated[Path | None, typer.Option(help="Authentication log.")] = None,
    redteam_file: Annotated[Path | None, typer.Option(help="Red-team ground truth.")] = None,
    output_dir: Annotated[Path | None, typer.Option(help="Where results are written.")] = None,
    nrows: Annotated[int | None, typer.Option(min=1, help="Read only the first N events.")] = None,
    contamination: Annotated[
        float | None, typer.Option(min=0.0, max=0.5, help="Expected anomaly share.")
    ] = None,
    threshold: Annotated[
        int | None, typer.Option(min=1, help="Failed logins needed to raise an alert.")
    ] = None,
    include_machine_accounts: Annotated[
        bool, typer.Option(help="Keep computer ($) and anonymous accounts.")
    ] = False,
    no_eval: Annotated[bool, typer.Option("--no-eval", help="Skip red-team comparison.")] = False,
    no_save: Annotated[bool, typer.Option("--no-save", help="Do not write output files.")] = False,
    verbose: VerboseOption = False,
    json_logs: JsonLogsOption = False,
) -> None:
    """Run the Phase 1 demo pipeline and print the security report.

    The red-team comparison it prints is an in-sample sanity check, not a
    held-out evaluation (that arrives with `evaluate` in Phase 3).
    """
    from sentinelgraph.ingest.readers import validate_file
    from sentinelgraph.pipeline import run_pipeline

    settings = _init(config, verbose, json_logs)
    if synthetic:
        settings.paths.auth_file = SYNTHETIC_AUTH_FILE
        settings.paths.redteam_file = SYNTHETIC_REDTEAM_FILE
    if auth_file is not None:
        settings.paths.auth_file = auth_file
    if redteam_file is not None:
        settings.paths.redteam_file = redteam_file
    if output_dir is not None:
        settings.paths.processed_dir = output_dir
    if nrows is not None:
        settings.data.nrows = nrows
    if contamination is not None:
        settings.model.contamination = contamination
    if threshold is not None:
        settings.rules.failed_login_threshold = threshold
    if include_machine_accounts:
        settings.data.include_machine_accounts = True

    if not validate_file(settings.paths.auth_file):
        typer.echo(
            f"Authentication log not found: {settings.paths.auth_file}\n"
            "Download the LANL dataset (see data/README.md) or use --synthetic.",
            err=True,
        )
        raise typer.Exit(code=1)

    result = run_pipeline(settings, evaluate=not no_eval, save=not no_save)
    typer.echo(result.report)


@app.command("make-synthetic")
def make_synthetic(
    output_dir: Annotated[Path, typer.Option(help="Destination folder.")] = FIXTURES_DIR,
    seed: Annotated[int, typer.Option(help="Random seed.")] = 7,
) -> None:
    """(Re)generate the deterministic synthetic dataset used by tests and CI."""
    from sentinelgraph.synthetic import write_synthetic_dataset

    auth_path, redteam_path, n_auth, n_redteam = write_synthetic_dataset(output_dir, seed)
    typer.echo(f"Wrote {n_auth:,} auth events to {auth_path}")
    typer.echo(f"Wrote {n_redteam:,} red-team events to {redteam_path}")


def _planned(command: str, phase: int, what: str) -> None:
    typer.echo(
        f"`sentinelgraph {command}` is not implemented yet: {what} arrives in Phase {phase}."
    )
    raise typer.Exit(code=2)


@app.command()
def ingest() -> None:
    """Chunked ingest of LANL logs into day-partitioned Parquet (Phase 2)."""
    _planned("ingest", 2, "chunked ingest to Parquet")


@app.command("build-features")
def build_features() -> None:
    """Build per-user, per-day features (Phase 4)."""
    _planned("build-features", 4, "the feature store")


@app.command()
def train() -> None:
    """Fit the detectors on the training time window (Phase 6)."""
    _planned("train", 6, "time-split detector training")


@app.command()
def evaluate() -> None:
    """Time-split evaluation with baselines and confidence intervals (Phase 3)."""
    _planned("evaluate", 3, "the evaluation harness")


@app.command()
def explain() -> None:
    """Explain individual alerts (Phase 7)."""
    _planned("explain", 7, "alert explanations")


@app.command()
def stream() -> None:
    """Replay events through the streaming scorer (Phase 10)."""
    _planned("stream", 10, "streaming detection")


@app.command()
def serve() -> None:
    """Start the API service (Phase 11)."""
    _planned("serve", 11, "the FastAPI service")


if __name__ == "__main__":
    app()
