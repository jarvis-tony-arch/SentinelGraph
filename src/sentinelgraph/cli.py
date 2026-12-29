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
    SYNTHETIC_SPLITS,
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
def ingest(
    config: ConfigOption = None,
    synthetic: Annotated[
        bool, typer.Option("--synthetic", help="Ingest the synthetic data in tests/fixtures/.")
    ] = False,
    auth_file: Annotated[Path | None, typer.Option(help="Authentication log.")] = None,
    redteam_file: Annotated[Path | None, typer.Option(help="Red-team ground truth.")] = None,
    output_dir: Annotated[
        Path | None, typer.Option(help="Parquet output folder (default: paths.parquet_dir).")
    ] = None,
    start_day: Annotated[int | None, typer.Option(min=0, help="First day to keep.")] = None,
    end_day: Annotated[int | None, typer.Option(min=0, help="Last day to keep.")] = None,
    nrows: Annotated[int | None, typer.Option(min=1, help="Stop after N rows.")] = None,
    skip_redteam: Annotated[
        bool, typer.Option("--skip-redteam", help="Only ingest the auth log.")
    ] = False,
    overwrite: Annotated[
        bool, typer.Option("--overwrite", help="Replace existing Parquet output.")
    ] = False,
    verbose: VerboseOption = False,
    json_logs: JsonLogsOption = False,
) -> None:
    """Stream LANL logs into validated, day-partitioned Parquet.

    Writes auth/day=<d>/ folders, redteam.parquet, JSON manifests with row
    counts, rejects and runtime, and samples of rejected rows.
    """
    from sentinelgraph.ingest.chunked import ingest_auth, ingest_redteam

    settings = _init(config, verbose, json_logs)
    if synthetic:
        settings.paths.auth_file = SYNTHETIC_AUTH_FILE
        settings.paths.redteam_file = SYNTHETIC_REDTEAM_FILE
    if auth_file is not None:
        settings.paths.auth_file = auth_file
    if redteam_file is not None:
        settings.paths.redteam_file = redteam_file
    if output_dir is not None:
        settings.paths.parquet_dir = output_dir
    if start_day is not None:
        settings.ingest.start_day = start_day
    if end_day is not None:
        settings.ingest.end_day = end_day

    out = settings.paths.parquet_dir
    try:
        manifest = ingest_auth(
            settings.paths.auth_file, out, settings.ingest, settings.accounts, nrows, overwrite
        )
        typer.echo(
            f"auth: {manifest['rows_written']:,} rows written, "
            f"{manifest['rows_rejected']:,} rejected, {manifest['days']} days, "
            f"{manifest['runtime_seconds']} s, peak memory {manifest['peak_rss_mb']} MB"
        )
        if not skip_redteam:
            rt = ingest_redteam(settings.paths.redteam_file, out, settings.accounts, overwrite)
            typer.echo(
                f"redteam: {rt['rows_written']:,} rows written, {rt['rows_rejected']:,} rejected"
            )
    except (FileNotFoundError, FileExistsError) as exc:
        typer.echo(f"{exc}", err=True)
        if isinstance(exc, FileNotFoundError):
            typer.echo(
                "Download the LANL dataset (see data/README.md) or use --synthetic.", err=True
            )
        raise typer.Exit(code=1) from exc
    typer.echo(f"Output: {out}")


@app.command()
def profile(
    config: ConfigOption = None,
    parquet_dir: Annotated[
        Path | None, typer.Option(help="Ingested Parquet (default: paths.parquet_dir).")
    ] = None,
    output_dir: Annotated[
        Path | None, typer.Option(help="Report folder (default: <results_dir>/data).")
    ] = None,
    verbose: VerboseOption = False,
    json_logs: JsonLogsOption = False,
) -> None:
    """Profile ingested data and red-team labels (evidence for the data card)."""
    from sentinelgraph.evaluation.data_profile import write_profile

    settings = _init(config, verbose, json_logs)
    source = parquet_dir or settings.paths.parquet_dir
    target = output_dir or settings.paths.results_dir / "data"
    try:
        json_path, md_path, _ = write_profile(source, target)
    except FileNotFoundError as exc:
        typer.echo(f"{exc}", err=True)
        raise typer.Exit(code=1) from exc
    typer.echo(md_path.read_text(encoding="utf-8"))
    typer.echo(f"Wrote {md_path} and {json_path}")


@app.command()
def splits(
    config: ConfigOption = None,
    split: Annotated[
        list[str] | None,
        typer.Option(
            "--split",
            help="name:first-last (inclusive days), repeatable, in time order. "
            "Default: fit:0-7 validate:8-14 test:15-29.",
        ),
    ] = None,
    parquet_dir: Annotated[
        Path | None, typer.Option(help="Ingested Parquet (default: paths.parquet_dir).")
    ] = None,
    verbose: VerboseOption = False,
    json_logs: JsonLogsOption = False,
) -> None:
    """Count auth events and red-team positives in candidate time splits."""
    from sentinelgraph.evaluation import splits as split_summary

    settings = _init(config, verbose, json_logs)
    try:
        parsed = split_summary.parse_splits(split or list(split_summary.PROPOSED_SPLITS))
        rows = split_summary.summarize_splits(parquet_dir or settings.paths.parquet_dir, parsed)
    except ValueError as exc:
        typer.echo(f"{exc}", err=True)
        raise typer.Exit(code=2) from exc
    except FileNotFoundError as exc:
        typer.echo(f"{exc}", err=True)
        raise typer.Exit(code=1) from exc
    typer.echo(split_summary.render_markdown(rows), nl=False)


@app.command("build-features")
def build_features(
    config: ConfigOption = None,
    parquet_dir: Annotated[
        Path | None, typer.Option(help="Ingested Parquet (default: paths.parquet_dir).")
    ] = None,
    output_dir: Annotated[
        Path | None, typer.Option(help="Feature folder (default: paths.features_dir).")
    ] = None,
    verbose: VerboseOption = False,
    json_logs: JsonLogsOption = False,
) -> None:
    """Build per user-day features for the evaluation days (fit start to test end)."""
    from sentinelgraph.features.daily import write_user_day_features

    settings = _init(config, verbose, json_logs)
    splits = settings.evaluation.splits
    try:
        path, manifest = write_user_day_features(
            parquet_dir or settings.paths.parquet_dir,
            output_dir or settings.paths.features_dir,
            splits["fit"][0],
            splits["test"][1],
            settings.evaluation.population,
            settings.features,
        )
    except (FileNotFoundError, ValueError) as exc:
        typer.echo(f"{exc}", err=True)
        raise typer.Exit(code=1) from exc
    typer.echo(
        f"{manifest['user_days']:,} user-days for {manifest['users']:,} users, days "
        f"{manifest['first_day']}-{manifest['last_day']}, {manifest['runtime_seconds']} s, "
        f"peak memory {manifest['peak_rss_mb']} MB -> {path}"
    )


@app.command()
def train() -> None:
    """Fit and save the detectors for serving (Phase 11).

    Evaluation does not need it: `sentinelgraph detectors` fits every detector
    on the fit window itself.
    """
    _planned("train", 11, "saving fitted detectors for the API")


def _evaluation_command(
    kind: str,
    config: Path | None,
    synthetic: bool,
    parquet_dir: Path | None,
    features_dir: Path | None,
    output_dir: Path | None,
    rebuild_features: bool,
    verbose: bool,
    json_logs: bool,
) -> None:
    """Shared body of `evaluate` and `ablate`: pick the data, run, print the report."""
    import tempfile

    if kind == "ablation":
        from sentinelgraph.evaluation.ablation import run_ablation as runner
    else:
        from sentinelgraph.evaluation.run import run_evaluation as runner

    settings = _init(config, verbose, json_logs)
    with tempfile.TemporaryDirectory() as tmp:
        if synthetic:
            from sentinelgraph.ingest.chunked import ingest_auth, ingest_redteam

            settings.evaluation.splits = dict(SYNTHETIC_SPLITS)
            source = Path(tmp) / "parquet"
            ingest_auth(SYNTHETIC_AUTH_FILE, source, settings.ingest, settings.accounts)
            ingest_redteam(SYNTHETIC_REDTEAM_FILE, source, settings.accounts)
            feats = Path(tmp) / "features"
            target = output_dir or settings.paths.results_dir / f"{kind}_synthetic"
        else:
            source = parquet_dir or settings.paths.parquet_dir
            feats = features_dir or settings.paths.features_dir
            target = output_dir or settings.paths.results_dir / kind
        try:
            paths, _ = runner(settings, source, feats, target, rebuild_features)
        except (FileNotFoundError, ValueError) as exc:
            typer.echo(f"{exc}", err=True)
            raise typer.Exit(code=1) from exc
        typer.echo(paths["markdown"].read_text(encoding="utf-8"))
        typer.echo("Wrote " + ", ".join(str(p) for p in paths.values()))


SyntheticEvalOption = Annotated[
    bool,
    typer.Option(
        "--synthetic",
        help="Use the bundled synthetic data (days 0/1/2 as fit/validate/test).",
    ),
]
ParquetDirOption = Annotated[
    Path | None, typer.Option(help="Ingested Parquet (default: paths.parquet_dir).")
]
FeaturesDirOption = Annotated[
    Path | None, typer.Option(help="User-day features (default: paths.features_dir).")
]
RebuildOption = Annotated[
    bool, typer.Option("--rebuild-features", help="Rebuild features even if up to date.")
]


@app.command()
def evaluate(
    config: ConfigOption = None,
    synthetic: SyntheticEvalOption = False,
    parquet_dir: ParquetDirOption = None,
    features_dir: FeaturesDirOption = None,
    output_dir: Annotated[
        Path | None, typer.Option(help="Results folder (default: <results_dir>/evaluation).")
    ] = None,
    rebuild_features: RebuildOption = False,
    verbose: VerboseOption = False,
    json_logs: JsonLogsOption = False,
) -> None:
    """Time-split evaluation of the baselines, with confidence intervals.

    Builds the user-day features first if they are missing or stale. Writes
    metrics.json, comparison.md and pr_curves.png.
    """
    _evaluation_command(
        "evaluation",
        config,
        synthetic,
        parquet_dir,
        features_dir,
        output_dir,
        rebuild_features,
        verbose,
        json_logs,
    )


@app.command()
def ablate(
    config: ConfigOption = None,
    synthetic: SyntheticEvalOption = False,
    parquet_dir: ParquetDirOption = None,
    features_dir: FeaturesDirOption = None,
    output_dir: Annotated[
        Path | None, typer.Option(help="Results folder (default: <results_dir>/ablation).")
    ] = None,
    rebuild_features: RebuildOption = False,
    verbose: VerboseOption = False,
    json_logs: JsonLogsOption = False,
) -> None:
    """Feature-family ablation: PR-AUC change as each family is added.

    Same splits and features as `evaluate`. Writes metrics.json, ablation.md
    and ablation.png.
    """
    _evaluation_command(
        "ablation",
        config,
        synthetic,
        parquet_dir,
        features_dir,
        output_dir,
        rebuild_features,
        verbose,
        json_logs,
    )


GraphDirOption = Annotated[
    Path | None, typer.Option(help="Graph tables (default: paths.graph_dir).")
]
RebuildGraphOption = Annotated[
    bool, typer.Option("--rebuild", help="Rebuild features and graph tables even if up to date.")
]


def _graph_sources(
    settings: Settings,
    synthetic: bool,
    tmp: str,
    parquet_dir: Path | None,
    features_dir: Path | None,
    graph_dir: Path | None,
) -> tuple[Path, Path, Path]:
    """Input folders, or the synthetic fixture ingested into ``tmp``."""
    if synthetic:
        from sentinelgraph.ingest.chunked import ingest_auth, ingest_redteam

        settings.evaluation.splits = dict(SYNTHETIC_SPLITS)
        source = Path(tmp) / "parquet"
        ingest_auth(SYNTHETIC_AUTH_FILE, source, settings.ingest, settings.accounts)
        ingest_redteam(SYNTHETIC_REDTEAM_FILE, source, settings.accounts)
        return source, Path(tmp) / "features", Path(tmp) / "graph"
    return (
        parquet_dir or settings.paths.parquet_dir,
        features_dir or settings.paths.features_dir,
        graph_dir or settings.paths.graph_dir,
    )


@app.command("build-graph")
def build_graph(
    config: ConfigOption = None,
    parquet_dir: ParquetDirOption = None,
    graph_dir: GraphDirOption = None,
    verbose: VerboseOption = False,
    json_logs: JsonLogsOption = False,
) -> None:
    """Build the authentication graphs, graph features and the learned link model.

    Covers the evaluation days (fit to test). Each day is scored against the
    graphs of earlier days only; the node2vec link model is fitted on the fit
    window. Writes to paths.graph_dir.
    """
    from sentinelgraph.graph.build import write_graph_tables
    from sentinelgraph.graph.learned import write_learned_tables

    settings = _init(config, verbose, json_logs)
    splits = settings.evaluation.splits
    target = graph_dir or settings.paths.graph_dir
    try:
        path, manifest = write_graph_tables(
            parquet_dir or settings.paths.parquet_dir,
            target,
            splits["fit"][0],
            splits["test"][1],
            settings.evaluation.population,
            settings.graph,
        )
        _, learned = write_learned_tables(target, splits["fit"], settings.link_model)
    except (FileNotFoundError, ValueError) as exc:
        typer.echo(f"{exc}", err=True)
        raise typer.Exit(code=1) from exc
    typer.echo(
        f"Wrote {path.parent}: {manifest['edges']:,} edges, {manifest['user_days']:,} user-days, "
        f"{manifest['scored_new_edges']:,} scored new edges in {manifest['runtime_seconds']} s; "
        f"learned link model on days {splits['fit'][0]}-{splits['fit'][1]}, "
        f"{learned['scored_edges']:,} edges scored in {learned['runtime_seconds']} s"
    )


@app.command("graph-evaluate")
def graph_evaluate(
    config: ConfigOption = None,
    synthetic: SyntheticEvalOption = False,
    parquet_dir: ParquetDirOption = None,
    features_dir: FeaturesDirOption = None,
    graph_dir: GraphDirOption = None,
    output_dir: Annotated[
        Path | None, typer.Option(help="Results folder (default: <results_dir>/graph).")
    ] = None,
    rebuild: RebuildGraphOption = False,
    verbose: VerboseOption = False,
    json_logs: JsonLogsOption = False,
) -> None:
    """Graph-based against tabular detection and their ensembles, same harness.

    Builds features and graph tables first if they are missing or stale.
    Writes metrics.json, summary.json, comparison.md and pr_curves.png.
    """
    import tempfile

    from sentinelgraph.evaluation.graph_compare import run_graph_evaluation

    settings = _init(config, verbose, json_logs)
    with tempfile.TemporaryDirectory() as tmp:
        source, feats, graph = _graph_sources(
            settings, synthetic, tmp, parquet_dir, features_dir, graph_dir
        )
        name = "graph_synthetic" if synthetic else "graph"
        target = output_dir or settings.paths.results_dir / name
        try:
            paths, _ = run_graph_evaluation(settings, source, feats, graph, target, rebuild)
        except (FileNotFoundError, ValueError) as exc:
            typer.echo(f"{exc}", err=True)
            raise typer.Exit(code=1) from exc
        typer.echo(paths["markdown"].read_text(encoding="utf-8"))
        typer.echo("Wrote " + ", ".join(str(p) for p in paths.values()))


@app.command("detectors")
def detectors(
    config: ConfigOption = None,
    synthetic: SyntheticEvalOption = False,
    parquet_dir: ParquetDirOption = None,
    features_dir: FeaturesDirOption = None,
    graph_dir: GraphDirOption = None,
    output_dir: Annotated[
        Path | None, typer.Option(help="Results folder (default: <results_dir>/detectors).")
    ] = None,
    rebuild: RebuildGraphOption = False,
    track: Annotated[
        bool, typer.Option(help="Log the run to MLflow, if the tracking extra is installed.")
    ] = True,
    verbose: VerboseOption = False,
    json_logs: JsonLogsOption = False,
) -> None:
    """Phase 6 detector suite: IF, LOF, ECOD, COPOD, autoencoder, link score, ensembles.

    Ensemble weights are chosen on the validation window; the final table is on
    the test window. Writes metrics.json, summary.json, comparison.md and
    pr_curves.png, and logs the run to MLflow when it is installed.
    """
    import tempfile

    from sentinelgraph.evaluation.detector_suite import run_detector_suite
    from sentinelgraph.evaluation.tracking import log_run

    settings = _init(config, verbose, json_logs)
    with tempfile.TemporaryDirectory() as tmp:
        source, feats, graph = _graph_sources(
            settings, synthetic, tmp, parquet_dir, features_dir, graph_dir
        )
        name = "detectors_synthetic" if synthetic else "detectors"
        target = output_dir or settings.paths.results_dir / name
        try:
            paths, results = run_detector_suite(settings, source, feats, graph, target, rebuild)
        except (FileNotFoundError, ValueError) as exc:
            typer.echo(f"{exc}", err=True)
            raise typer.Exit(code=1) from exc
        typer.echo(paths["markdown"].read_text(encoding="utf-8"))
        typer.echo("Wrote " + ", ".join(str(p) for p in paths.values()))
        if track:
            params = {
                "synthetic": synthetic,
                "evaluation": settings.evaluation.model_dump(mode="json"),
                "detectors": settings.detectors.model_dump(mode="json"),
                "ensemble_weights": results["ensemble_selection"]["weights"],
            }
            run_id = log_run(settings.tracking, name, results, params, paths)
            if run_id:
                typer.echo(f"MLflow run {run_id} ({settings.tracking.uri})")


@app.command("attack-paths")
def attack_paths(
    config: ConfigOption = None,
    synthetic: SyntheticEvalOption = False,
    parquet_dir: ParquetDirOption = None,
    graph_dir: GraphDirOption = None,
    output_dir: Annotated[
        Path | None, typer.Option(help="Results folder (default: <results_dir>/graph).")
    ] = None,
    split: Annotated[str, typer.Option(help="Split to report: validate or test.")] = "test",
    top: Annotated[int, typer.Option(min=1, help="Most suspicious flagged users to draw.")] = 10,
    model: Annotated[
        str,
        typer.Option(help="link: explainable score, new edges only; learned: node2vec model."),
    ] = "link",
    rebuild: RebuildGraphOption = False,
    verbose: VerboseOption = False,
    json_logs: JsonLogsOption = False,
) -> None:
    """Reconstruct and draw attack paths for users flagged by a graph link model.

    Draws the top flagged users and every flagged red-team user, and checks
    each path against the red-team events. Writes attack_paths.md,
    attack_paths.json and one PNG per user (with a _learned suffix for
    --model learned).
    """
    import tempfile

    from sentinelgraph.graph.report import run_attack_paths

    settings = _init(config, verbose, json_logs)
    with tempfile.TemporaryDirectory() as tmp:
        source, _, graph = _graph_sources(settings, synthetic, tmp, parquet_dir, None, graph_dir)
        name = "graph_synthetic" if synthetic else "graph"
        target = output_dir or settings.paths.results_dir / name
        try:
            paths, _ = run_attack_paths(settings, source, graph, target, split, top, rebuild, model)
        except (FileNotFoundError, ValueError) as exc:
            typer.echo(f"{exc}", err=True)
            raise typer.Exit(code=1) from exc
        typer.echo(paths["markdown"].read_text(encoding="utf-8"))
        typer.echo("Wrote " + ", ".join(str(p) for p in paths.values()))


@app.command()
def explain(
    config: ConfigOption = None,
    synthetic: SyntheticEvalOption = False,
    parquet_dir: ParquetDirOption = None,
    features_dir: FeaturesDirOption = None,
    output_dir: Annotated[
        Path | None, typer.Option(help="Results folder (default: <results_dir>/explain).")
    ] = None,
    user: Annotated[
        str | None, typer.Option(help="Explain one user-day instead, e.g. U123@DOM1.")
    ] = None,
    day: Annotated[int | None, typer.Option(help="The day of --user.")] = None,
    rebuild: RebuildGraphOption = False,
    verbose: VerboseOption = False,
    json_logs: JsonLogsOption = False,
) -> None:
    """Explain alerts: top reasons in plain language, global view, sanity checks (Phase 7).

    Alerts are the top user-days of each validation and test day by ECOD. Writes
    explanations.md (global view and checks), alerts.md, explanations.json,
    alerts.json and feature_drivers.png. With --user and --day, prints the
    explanation of that one user-day.
    """
    import tempfile

    from sentinelgraph.explain.report import explain_one, run_explain

    settings = _init(config, verbose, json_logs)
    if (user is None) != (day is None):
        typer.echo("--user and --day go together", err=True)
        raise typer.Exit(code=2)
    with tempfile.TemporaryDirectory() as tmp:
        source, feats, _ = _graph_sources(settings, synthetic, tmp, parquet_dir, features_dir, None)
        try:
            if user is not None and day is not None:
                e = explain_one(settings, source, feats, user, day)
                typer.echo(f"{e.user}, day {e.day}: score {e.score:.1f}")
                for i, r in enumerate(e.reasons, start=1):
                    typer.echo(f"  {i}. {r.text}")
                return
            target = output_dir or settings.paths.results_dir / (
                "explain_synthetic" if synthetic else "explain"
            )
            paths, _ = run_explain(settings, source, feats, target, rebuild, synthetic)
        except (FileNotFoundError, ValueError) as exc:
            typer.echo(f"{exc}", err=True)
            raise typer.Exit(code=1) from exc
        typer.echo(paths["summary_markdown"].read_text(encoding="utf-8"))
        typer.echo("Wrote " + ", ".join(str(p) for p in paths.values()))


AttackDirOption = Annotated[
    Path | None,
    typer.Option(help="ATT&CK corpus folder (default: paths.attack_dir, data/attack)."),
]


@app.command("attack-ingest")
def attack_ingest(
    config: ConfigOption = None,
    source: Annotated[
        Path | None,
        typer.Option(help="A local STIX bundle instead of downloading the configured release."),
    ] = None,
    attack_dir: AttackDirOption = None,
    verbose: VerboseOption = False,
    json_logs: JsonLogsOption = False,
) -> None:
    """Download MITRE ATT&CK Enterprise and chunk it by technique (Phase 8).

    Fetches the release named by attack.version from the mitre/cti repository
    (kept under <attack_dir>/raw and checked against attack.sha256), then
    writes techniques.json, chunks.json and manifest.json.
    """
    import json

    from sentinelgraph.attack.corpus import ingest_attack

    settings = _init(config, verbose, json_logs)
    target = attack_dir or settings.paths.attack_dir
    try:
        manifest = ingest_attack(settings.attack, target, source)
    except (OSError, ValueError) as exc:
        typer.echo(f"{exc}", err=True)
        raise typer.Exit(code=1) from exc
    typer.echo(json.dumps(manifest, indent=2))


ModeOption = Annotated[
    str,
    typer.Option(help="bm25, dense, hybrid or hybrid_rerank (dense modes need the rag extra)."),
]


@app.command("attack-search")
def attack_search(
    query: Annotated[str | None, typer.Argument(help="Free-text query.")] = None,
    config: ConfigOption = None,
    user: Annotated[
        str | None, typer.Option(help="Build the query from this user-day's alert evidence.")
    ] = None,
    day: Annotated[int | None, typer.Option(help="The day of --user.")] = None,
    mode: ModeOption = "hybrid_rerank",
    k: Annotated[int | None, typer.Option("-k", help="Techniques to return.")] = None,
    attack_dir: AttackDirOption = None,
    synthetic: SyntheticEvalOption = False,
    parquet_dir: ParquetDirOption = None,
    features_dir: FeaturesDirOption = None,
    json_output: Annotated[bool, typer.Option("--json", help="Print JSON.")] = False,
    verbose: VerboseOption = False,
    json_logs: JsonLogsOption = False,
) -> None:
    """Search ATT&CK techniques for a query or for an alert's evidence (Phase 8).

    With --user and --day, the query is built from that user-day's top reasons
    (Phase 7) and its authentication types, logon types and ticket requests.
    """
    import json
    import tempfile

    from sentinelgraph.attack.corpus import load_corpus
    from sentinelgraph.attack.query import build_query, evidence_for_user_day
    from sentinelgraph.attack.retriever import build_retriever

    settings = _init(config, verbose, json_logs)
    if (user is None) != (day is None) or (query is None) == (user is None):
        typer.echo("Give a query, or --user and --day (not both)", err=True)
        raise typer.Exit(code=2)
    target = attack_dir or settings.paths.attack_dir
    try:
        evidence = None
        if user is not None and day is not None:
            from sentinelgraph.explain.report import explain_one

            with tempfile.TemporaryDirectory() as tmp:
                source, feats, _ = _graph_sources(
                    settings, synthetic, tmp, parquet_dir, features_dir, None
                )
                explanation = explain_one(settings, source, feats, user, day)
                reasons = [(r.feature, r.direction) for r in explanation.reasons]
                evidence = evidence_for_user_day(reasons, source, user, day)
            query = build_query(evidence)
        assert query is not None
        corpus = load_corpus(target)
        retriever = build_retriever(corpus, settings.attack, target, dense=mode != "bm25")
        hits = retriever.search(query, k=k, mode=mode)
    except (FileNotFoundError, ValueError, RuntimeError) as exc:
        typer.echo(f"{exc}", err=True)
        raise typer.Exit(code=1) from exc
    version = corpus.manifest.get("attack_version")
    if json_output:
        out = {
            "query": query,
            "mode": mode,
            "attack_version": version,
            "evidence": evidence.to_dict() if evidence else None,
            "hits": [h.to_dict() for h in hits],
        }
        typer.echo(json.dumps(out, indent=2))
        return
    typer.echo(f"Query: {query}")
    typer.echo(f"ATT&CK v{version}, mode {mode}:")
    for h in hits:
        typer.echo(f"  {h.rank}. {h.technique_id} {h.name} ({', '.join(h.tactics)})  {h.url}")


@app.command("attack-evaluate")
def attack_evaluate(
    config: ConfigOption = None,
    modes: Annotated[
        str,
        typer.Option(help="Comma-separated modes; the last is compared against the others."),
    ] = "bm25,dense,hybrid,hybrid_rerank",
    gold: Annotated[Path | None, typer.Option(help="Gold set (default: attack.gold_file).")] = None,
    attack_dir: AttackDirOption = None,
    output_dir: Annotated[
        Path | None, typer.Option(help="Results folder (default: <results_dir>/attack).")
    ] = None,
    verbose: VerboseOption = False,
    json_logs: JsonLogsOption = False,
) -> None:
    """Recall@5 and MRR of BM25, dense, hybrid and hybrid + reranker on the gold set (Phase 8).

    Writes retrieval.md and retrieval.json.
    """
    from sentinelgraph.attack.evaluate import run_attack_evaluation

    settings = _init(config, verbose, json_logs)
    target = output_dir or settings.paths.results_dir / "attack"
    try:
        run_attack_evaluation(
            settings,
            attack_dir or settings.paths.attack_dir,
            target,
            [m.strip() for m in modes.split(",") if m.strip()],
            gold,
        )
    except (FileNotFoundError, ValueError, RuntimeError) as exc:
        typer.echo(f"{exc}", err=True)
        raise typer.Exit(code=1) from exc
    typer.echo((target / "retrieval.md").read_text(encoding="utf-8"))
    typer.echo(f"Wrote {target / 'retrieval.md'}, {target / 'retrieval.json'}")


ProviderOption = Annotated[
    str | None,
    typer.Option(
        help="template, anthropic, openai or ollama (default: agent.provider, which "
        "SENTINELGRAPH_AGENT__PROVIDER sets)."
    ),
]


def _agent_settings(settings: Settings, provider: str | None) -> None:
    if provider is not None:
        settings.agent.provider = provider  # type: ignore[assignment]  # validated on assignment
    settings.agent.resolved_model()  # fail early if openai/ollama has no model


@app.command("investigate")
def investigate_cmd(
    user: Annotated[str, typer.Option(help="The user, e.g. U636@DOM1.")],
    day: Annotated[int, typer.Option(help="The day to investigate.")],
    config: ConfigOption = None,
    provider: ProviderOption = None,
    synthetic: SyntheticEvalOption = False,
    parquet_dir: ParquetDirOption = None,
    features_dir: FeaturesDirOption = None,
    graph_dir: GraphDirOption = None,
    attack_dir: AttackDirOption = None,
    json_output: Annotated[bool, typer.Option("--json", help="Print the report as JSON.")] = False,
    verbose: VerboseOption = False,
    json_logs: JsonLogsOption = False,
) -> None:
    """Investigate one user-day and print a grounded incident report (Phase 9)."""
    import tempfile

    from pydantic import ValidationError

    from sentinelgraph.agent.evaluate import alert_for, build_context
    from sentinelgraph.agent.loop import investigate
    from sentinelgraph.agent.providers import make_provider
    from sentinelgraph.agent.schema import render_markdown

    settings = _init(config, verbose, json_logs)
    try:
        _agent_settings(settings, provider)
        with tempfile.TemporaryDirectory() as tmp:
            source, feats, graph = _graph_sources(
                settings, synthetic, tmp, parquet_dir, features_dir, graph_dir
            )
            ctx, features, explainer = build_context(
                settings, source, feats, graph, attack_dir or settings.paths.attack_dir
            )
            alert = alert_for(settings, features, explainer, user, day)
            report = investigate(ctx, alert, make_provider(settings.agent))
    except (FileNotFoundError, ValueError, RuntimeError, ValidationError) as exc:
        typer.echo(f"{exc}", err=True)
        raise typer.Exit(code=1) from exc
    typer.echo(report.model_dump_json(indent=2) if json_output else render_markdown(report))
    if report.status != "validated":
        raise typer.Exit(code=3)


@app.command("agent-evaluate")
def agent_evaluate(
    config: ConfigOption = None,
    provider: ProviderOption = None,
    split: Annotated[str, typer.Option(help="validate or test.")] = "test",
    limit: Annotated[
        int | None, typer.Option(help="Investigate a seeded random sample of this many alerts.")
    ] = None,
    synthetic: SyntheticEvalOption = False,
    parquet_dir: ParquetDirOption = None,
    features_dir: FeaturesDirOption = None,
    graph_dir: GraphDirOption = None,
    attack_dir: AttackDirOption = None,
    output_dir: Annotated[
        Path | None, typer.Option(help="Results folder (default: <results_dir>/agent).")
    ] = None,
    label_file: Annotated[
        Path | None,
        typer.Option(
            help="Labelling sheet to write (default: agent.label_file; with --synthetic, "
            "<output-dir>/reports_to_label.csv). Never overwrites a sheet with labels."
        ),
    ] = None,
    no_labels: Annotated[bool, typer.Option("--no-labels", help="Write no sheet.")] = False,
    verbose: VerboseOption = False,
    json_logs: JsonLogsOption = False,
) -> None:
    """Write an incident report for every alert of a split and evaluate them (Phase 9).

    Measures citation validity and numeric consistency (first draft and final),
    cost and latency, and writes the human labelling sheet. A real provider is
    billed for every report: try --limit first.
    """
    import shlex
    import sys
    import tempfile

    from pydantic import ValidationError

    from sentinelgraph.agent.evaluate import run_agent_evaluation

    settings = _init(config, verbose, json_logs)
    target = output_dir or settings.paths.results_dir / "agent"
    sheet = None
    if not no_labels:
        sheet = label_file or (
            target / "reports_to_label.csv" if synthetic else settings.agent.label_file
        )
    command = "sentinelgraph " + " ".join(shlex.quote(a) for a in sys.argv[1:])
    try:
        _agent_settings(settings, provider)
        with tempfile.TemporaryDirectory() as tmp:
            source, feats, graph = _graph_sources(
                settings, synthetic, tmp, parquet_dir, features_dir, graph_dir
            )
            paths, _ = run_agent_evaluation(
                settings,
                source,
                feats,
                graph,
                attack_dir or settings.paths.attack_dir,
                target,
                split=split,
                limit=limit,
                label_file=sheet,
                command=command,
            )
    except (FileNotFoundError, FileExistsError, ValueError, RuntimeError, ValidationError) as exc:
        typer.echo(f"{exc}", err=True)
        raise typer.Exit(code=1) from exc
    typer.echo(paths["markdown"].read_text(encoding="utf-8"))
    typer.echo("Wrote " + ", ".join(str(p) for p in paths.values()))


@app.command("agent-score-labels")
def agent_score_labels(
    config: ConfigOption = None,
    labels: Annotated[
        Path | None, typer.Option(help="The filled-in sheet (default: agent.label_file).")
    ] = None,
    output_dir: Annotated[
        Path | None, typer.Option(help="Results folder (default: <results_dir>/agent).")
    ] = None,
    verbose: VerboseOption = False,
    json_logs: JsonLogsOption = False,
) -> None:
    """Score the human labels (technique_correct, faithful, actionable) of the sheet."""
    import json

    from sentinelgraph.agent.evaluate import render_labels, score_labels

    settings = _init(config, verbose, json_logs)
    sheet = labels or settings.agent.label_file
    target = output_dir or settings.paths.results_dir / "agent"
    try:
        scores = score_labels(sheet)
    except FileNotFoundError as exc:
        typer.echo(f"{exc}", err=True)
        raise typer.Exit(code=1) from exc
    target.mkdir(parents=True, exist_ok=True)
    text = render_labels(scores)
    (target / "human_labels.md").write_text(text, encoding="utf-8", newline="\n")
    (target / "human_labels.json").write_text(
        json.dumps(scores, indent=1) + "\n", encoding="utf-8", newline="\n"
    )
    typer.echo(text)
    typer.echo(f"Wrote {target / 'human_labels.md'}, {target / 'human_labels.json'}")


CheckpointOption = Annotated[
    str | None,
    typer.Option(help="State snapshots: none, file or redis (default: stream.checkpoint)."),
]
SpeedupOption = Annotated[
    float | None,
    typer.Option(help="Event time / wall time; 0: as fast as possible (default: stream.speedup)."),
]


def _stream_settings(
    settings: Settings,
    checkpoint: str | None,
    speedup: float | None = None,
    batch_events: int | None = None,
    bootstrap_servers: str | None = None,
) -> None:
    cfg = settings.stream
    if checkpoint is not None:
        cfg.checkpoint = checkpoint  # type: ignore[assignment]
    if speedup is not None:
        cfg.speedup = speedup
    if batch_events is not None:
        cfg.batch_events = batch_events
    if bootstrap_servers is not None:
        cfg.bootstrap_servers = bootstrap_servers


BootstrapOption = Annotated[
    str | None,
    typer.Option(help="Kafka / Redpanda brokers (default: stream.bootstrap_servers)."),
]


@app.command("stream-produce")
def stream_produce(
    config: ConfigOption = None,
    synthetic: SyntheticEvalOption = False,
    parquet_dir: ParquetDirOption = None,
    speedup: SpeedupOption = None,
    batch_events: Annotated[int | None, typer.Option(help="Events per message.")] = None,
    bootstrap_servers: BootstrapOption = None,
    verbose: VerboseOption = False,
    json_logs: JsonLogsOption = False,
) -> None:
    """Replay the streamed days to the events topic in event-time order (Phase 10).

    Needs a Kafka-protocol broker (``docker compose up -d redpanda``) and the
    optional stream extra.
    """
    import tempfile

    from pydantic import ValidationError

    from sentinelgraph.stream.broker import KafkaBroker, ensure_topics
    from sentinelgraph.stream.replay import replay
    from sentinelgraph.stream.scorer import stream_days

    settings = _init(config, verbose, json_logs)
    try:
        _stream_settings(settings, None, speedup, batch_events, bootstrap_servers)
        cfg = settings.stream
        with tempfile.TemporaryDirectory() as tmp:
            source, _, _ = _graph_sources(settings, synthetic, tmp, parquet_dir, None, None)
            days = stream_days(settings, source)
            ensure_topics(cfg)
            broker = KafkaBroker(cfg)
            stats = replay(broker, cfg.events_topic, source, days, cfg.batch_events, cfg.speedup)
            broker.close()
    except (OSError, ValueError, RuntimeError, ValidationError) as exc:
        typer.echo(f"{exc}", err=True)
        raise typer.Exit(code=1) from exc
    typer.echo(
        f"Sent {stats.events:,} events of days {days[0]}-{days[-1]} in {stats.messages:,} "
        f"messages, {stats.seconds:,.1f} s ({stats.events_per_second:,.0f} events/s); "
        f"at most {stats.behind_seconds_max:,.2f} s behind schedule."
    )


@app.command()
def stream(
    config: ConfigOption = None,
    synthetic: SyntheticEvalOption = False,
    parquet_dir: ParquetDirOption = None,
    features_dir: FeaturesDirOption = None,
    graph_dir: GraphDirOption = None,
    output_dir: Annotated[
        Path | None, typer.Option(help="Report folder (default: <results_dir>/stream_kafka).")
    ] = None,
    checkpoint: CheckpointOption = None,
    bootstrap_servers: BootstrapOption = None,
    verbose: VerboseOption = False,
    json_logs: JsonLogsOption = False,
) -> None:
    """Consume the events topic, score it and publish to the alerts topic (Phase 10).

    Warms up on the days before the streamed ones (or loads that state from the
    checkpoint), then runs until the producer's end-of-replay watermark. A
    restarted scorer resumes after its last closed day; events of days it has
    already closed are skipped. Writes the same report as stream-evaluate.
    """
    import shlex
    import sys
    import tempfile
    import time

    from pydantic import ValidationError

    from sentinelgraph.stream.broker import KafkaBroker, ensure_topics
    from sentinelgraph.stream.checkpoint import make_checkpointer
    from sentinelgraph.stream.evaluate import stream_report, write_report
    from sentinelgraph.stream.scorer import consume, stream_days, warm_up
    from sentinelgraph.utils.run_info import PeakMemory

    settings = _init(config, verbose, json_logs)
    target = output_dir or settings.paths.results_dir / "stream_kafka"
    command = "sentinelgraph " + " ".join(shlex.quote(a) for a in sys.argv[1:])
    try:
        _stream_settings(settings, checkpoint, bootstrap_servers=bootstrap_servers)
        cfg = settings.stream
        with tempfile.TemporaryDirectory() as tmp:
            source, feats, graph = _graph_sources(
                settings, synthetic, tmp, parquet_dir, features_dir, graph_dir
            )
            started = time.perf_counter()
            memory = PeakMemory()
            days = stream_days(settings, source)
            scorer, warm = warm_up(
                settings,
                source,
                days[0],
                make_checkpointer(cfg, "warm"),
                memory,
                live=make_checkpointer(cfg, "latest"),
                resume=True,  # a restarted scorer continues after its last closed day
            )
            ensure_topics(cfg)
            broker = KafkaBroker(cfg, consume=[cfg.events_topic])
            alerts: list[dict[str, object]] = []
            typer.echo("Scorer ready; waiting for events.", err=True)
            loop = time.perf_counter()
            consume(
                scorer,
                broker,
                cfg.events_topic,
                cfg.alerts_topic,
                cfg.poll_timeout_seconds,
                cfg.idle_timeout_seconds,
                on_alert=alerts.append,
            )
            broker.close()
            run = {
                "broker": "kafka",
                "command": command,
                "days": [d.day for d in scorer.days] or days,
                "batch_events": None,
                "speedup": None,
                "paced": True,
                "alerts_per_day": cfg.alerts_per_day,
                "warm_up": warm,
                "stream_seconds": time.perf_counter() - loop,
                "end_to_end_meaningful": True,
                "peak_rss_mb": memory.peak_mb,
            }
            report = stream_report(settings, scorer, alerts, run, source, feats, graph)
            report["run"]["total_seconds"] = round(time.perf_counter() - started, 1)
            path = write_report(report, alerts, target)
    except (OSError, ValueError, RuntimeError, ValidationError) as exc:
        typer.echo(f"{exc}", err=True)
        raise typer.Exit(code=1) from exc
    typer.echo(path.read_text(encoding="utf-8"))
    typer.echo(f"Wrote {path}")


@app.command("stream-evaluate")
def stream_evaluate(
    config: ConfigOption = None,
    synthetic: SyntheticEvalOption = False,
    parquet_dir: ParquetDirOption = None,
    features_dir: FeaturesDirOption = None,
    graph_dir: GraphDirOption = None,
    output_dir: Annotated[
        Path | None, typer.Option(help="Report folder (default: <results_dir>/stream).")
    ] = None,
    speedup: Annotated[
        float, typer.Option(help="Event time / wall time; 0 (default): as fast as possible.")
    ] = 0.0,
    checkpoint: CheckpointOption = None,
    verbose: VerboseOption = False,
    json_logs: JsonLogsOption = False,
) -> None:
    """Replay the test window through the in-process broker and scorer (Phase 10).

    Measures throughput, latency, memory and time-to-detect per red-team user,
    and checks that the streamed end-of-day features, scores and edge scores
    equal the batch ones.
    """
    import shlex
    import sys
    import tempfile

    from pydantic import ValidationError

    from sentinelgraph.stream.evaluate import render_report, run_stream_evaluation

    settings = _init(config, verbose, json_logs)
    target = output_dir or settings.paths.results_dir / "stream"
    command = "sentinelgraph " + " ".join(shlex.quote(a) for a in sys.argv[1:])
    try:
        _stream_settings(settings, checkpoint)
        with tempfile.TemporaryDirectory() as tmp:
            source, feats, graph = _graph_sources(
                settings, synthetic, tmp, parquet_dir, features_dir, graph_dir
            )
            if synthetic:
                settings.stream.checkpoint_dir = Path(tmp) / "checkpoint"
            report = run_stream_evaluation(
                settings, source, feats, graph, target, speedup=speedup, command=command
            )
    except (OSError, ValueError, RuntimeError, ValidationError) as exc:
        typer.echo(f"{exc}", err=True)
        raise typer.Exit(code=1) from exc
    typer.echo(render_report(report))
    typer.echo(
        f"Wrote {target / 'stream_eval.md'}, {target / 'stream_eval.json'}, "
        f"{target / 'alerts.jsonl'}"
    )


@app.command()
def serve() -> None:
    """Start the API service (Phase 11)."""
    _planned("serve", 11, "the FastAPI service")


if __name__ == "__main__":
    app()
