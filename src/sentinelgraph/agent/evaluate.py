"""Phase 9 evaluation: an incident report for every alert of a split.

Alerts are the Phase 7 alerts: the top ``K`` user-days of each day by the
explained detector fitted on the fit window (``K`` = the largest evaluation
budget). Each gets a report from the configured provider. Measured:

* **citation validity**: cited event IDs (and ATT&CK IDs) that a tool returned,
  pooled over reports;
* **numeric consistency**: numbers and clock times in the report text that
  match a tool output;
* both for the **first draft** (the model before any feedback) and for the
  **final** report (after up to ``max_attempts - 1`` regenerations);
* pass rates, flagged reports, weak-signal alerts and how they were reported,
  cost and latency per report.

Rates come with a 95% percentile bootstrap interval over reports.

Then a labelling sheet: ``agent.label_sample`` reports drawn at random (seeded)
with empty ``technique_correct``, ``faithful`` and ``actionable`` columns for a
person to fill in, and :func:`score_labels` to score it. Red-team labels are
used only to count how many reports are on red-team user-days; the agent and
the sheet never see them.
"""

import csv
import json
import re
import shutil
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from sentinelgraph import __version__
from sentinelgraph.agent.loop import investigate
from sentinelgraph.agent.providers import make_provider
from sentinelgraph.agent.schema import IncidentReport, render_markdown
from sentinelgraph.agent.tools import Alert, GraphData, InvestigationContext, make_search
from sentinelgraph.config.settings import Settings
from sentinelgraph.evaluation.ablation import _portable_path
from sentinelgraph.evaluation.harness import _in_days
from sentinelgraph.evaluation.run import ensure_features
from sentinelgraph.explain.reasons import AlertExplainer
from sentinelgraph.explain.report import daily_alerts
from sentinelgraph.features.daily import load_user_day_features
from sentinelgraph.utils.logging_utils import fields, get_logger
from sentinelgraph.utils.run_info import PeakMemory, git_commit

logger = get_logger(__name__)

LABEL_COLUMNS = ["technique_correct", "faithful", "actionable"]
SHEET_COLUMNS = [
    "report_id",
    "user",
    "day",
    "provider",
    "model",
    "status",
    "severity",
    "confidence",
    "insufficient_evidence",
    "techniques",
    "report_file",
    *LABEL_COLUMNS,
    "notes",
]
YES, NO = {"y", "yes"}, {"n", "no"}


def file_stem(alert_id: str) -> str:
    """A file name for a report that is valid on every OS (LANL users include ``U1@?``).

    Characters outside ``[A-Za-z0-9@._-]`` become ``_``, and a short hash of the
    original ID is added when anything changed, so two alerts never share a file.
    """
    import hashlib

    safe = re.sub(r"[^A-Za-z0-9@._-]", "_", alert_id)
    if safe == alert_id:
        return safe
    return f"{safe}-{hashlib.sha1(alert_id.encode()).hexdigest()[:6]}"


# --------------------------------------------------------------------- setup
def build_context(
    settings: Settings, parquet_dir: Path, features_dir: Path, graph_dir: Path, attack_dir: Path
) -> tuple[InvestigationContext, pd.DataFrame, AlertExplainer]:
    """Features, the fitted explainer, graph tables and the ATT&CK retriever."""
    from sentinelgraph.graph.build import EDGE_SCORES_FILE, EDGES_FILE, ensure_graph

    ev = settings.evaluation
    features = load_user_day_features(ensure_features(settings, parquet_dir, features_dir))
    fit_rows = features[_in_days(features, ev.splits["fit"])].reset_index(drop=True)
    explainer = AlertExplainer(settings.explain).fit(fit_rows)
    first, last = ev.splits["fit"][0], ev.splits["test"][1]
    graph_dir = Path(graph_dir)
    ensure_graph(parquet_dir, graph_dir, first, last, ev.population, settings.graph)
    graph = GraphData(
        pd.read_parquet(graph_dir / EDGES_FILE),
        pd.read_parquet(graph_dir / EDGE_SCORES_FILE),
        settings.graph,
        first,
    )
    search = None
    mode: str = settings.agent.search_mode
    try:
        from sentinelgraph.attack.corpus import load_corpus
        from sentinelgraph.attack.retriever import build_retriever

        corpus = load_corpus(attack_dir)
        try:
            retriever = build_retriever(corpus, settings.attack, attack_dir, dense=mode != "bm25")
        except RuntimeError as exc:
            logger.warning("agent_search_bm25_only", extra=fields(reason=str(exc)))
            retriever, mode = (
                build_retriever(corpus, settings.attack, attack_dir, dense=False),
                "bm25",
            )
        search = make_search(corpus, retriever, mode)
    except FileNotFoundError as exc:
        logger.warning("agent_no_attack_corpus", extra=fields(reason=str(exc)))
        mode = "none"
    ctx = InvestigationContext(settings, parquet_dir, features, graph, search, mode)
    return ctx, features, explainer


def split_alerts(
    settings: Settings, features: pd.DataFrame, explainer: AlertExplainer, split: str
) -> list[Alert]:
    """The split's alerts, explained, in (day, rank) order."""
    ev = settings.evaluation
    if split not in ev.splits or split == "fit":
        raise ValueError(f"split must be one of {[s for s in ev.splits if s != 'fit']}")
    rows = features[_in_days(features, ev.splits[split])].reset_index(drop=True)
    alerts = daily_alerts(rows, explainer.score(rows), max(ev.budgets))
    explanations = explainer.explain(rows.iloc[alerts["index"].to_numpy()], features)
    return [
        Alert(
            alert_id=f"{split}-d{e.day}-{e.user}",
            split=split,
            user=e.user,
            day=int(e.day),
            score=float(a["score"]),
            rank=int(a["rank"]),
            explanation=e,
        )
        for e, (_, a) in zip(explanations, alerts.iterrows(), strict=True)
    ]


def alert_for(
    settings: Settings, features: pd.DataFrame, explainer: AlertExplainer, user: str, day: int
) -> Alert:
    """Any user-day as an alert (its rank among the day's user-days by the detector)."""
    rows = features[features["day"] == day].reset_index(drop=True)
    mine = rows.index[rows["user"] == user]
    if not len(mine):
        raise ValueError(f"No activity for {user} on day {day}")
    scores = explainer.score(rows)
    i = int(mine[0])
    rank = int((scores > scores[i]).sum()) + 1
    explanation = explainer.explain(rows.iloc[[i]], features)[0]
    split = next((s for s, (a, b) in settings.evaluation.splits.items() if a <= day <= b), "other")
    return Alert(f"{split}-d{day}-{user}", split, user, day, float(scores[i]), rank, explanation)


# ------------------------------------------------------------------ metrics
def _bootstrap(num: np.ndarray, den: np.ndarray, draws: int, seed: int) -> list[float] | None:
    """95% percentile interval of sum(num)/sum(den), resampling reports."""
    if den.sum() == 0:
        return None
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(num), size=(draws, len(num)))
    n, d = num[idx].sum(axis=1), den[idx].sum(axis=1)
    rates = n[d > 0] / d[d > 0]
    return [round(float(np.quantile(rates, 0.025)), 4), round(float(np.quantile(rates, 0.975)), 4)]


def _rates(checks: list[Any], draws: int, seed: int) -> dict[str, Any]:
    present = [c for c in checks if c is not None]

    def pair(a: str, b: str) -> dict[str, Any]:
        num = np.array([getattr(c, a) for c in present], dtype=float)
        den = np.array([getattr(c, b) for c in present], dtype=float)
        rate = float(num.sum() / den.sum()) if den.sum() else None
        return {
            "rate": None if rate is None else round(rate, 4),
            "valid": int(num.sum()),
            "total": int(den.sum()),
            "ci95": _bootstrap(num, den, draws, seed) if len(present) else None,
        }

    return {
        "reports": len(present),
        "passed": sum(c.passed for c in present),
        "event_citations": pair("event_ids_valid", "event_ids_cited"),
        "technique_citations": pair("techniques_valid", "techniques_cited"),
        "numbers": pair("numbers_matched", "numbers_checked"),
    }


def _stats(values: list[float]) -> dict[str, float] | None:
    if not values:
        return None
    a = np.array(values, dtype=float)
    return {
        "mean": round(float(a.mean()), 6),
        "median": round(float(np.median(a)), 6),
        "p95": round(float(np.quantile(a, 0.95)), 6),
        "total": round(float(a.sum()), 6),
    }


def summarise(reports: list[IncidentReport], draws: int = 1000, seed: int = 0) -> dict[str, Any]:
    statuses = {s: sum(r.status == s for r in reports) for s in ("validated", "flagged", "failed")}
    weak = [r for r in reports if r.signal == "weak"]
    said = [r for r in reports if r.report is not None and r.report.insufficient_evidence]
    costs = [r.cost_usd for r in reports if r.cost_usd is not None]
    return {
        "reports": len(reports),
        "status": statuses,
        "first_draft": _rates([r.first_check for r in reports], draws, seed),
        "final": _rates([r.check for r in reports], draws, seed),
        "mean_attempts": round(float(np.mean([r.attempts for r in reports])), 3)
        if reports
        else None,
        "weak_signal_alerts": len(weak),
        "weak_reported_insufficient": sum(
            r.report is not None and r.report.insufficient_evidence for r in weak
        ),
        "reports_saying_insufficient": len(said),
        "severity": {
            s: sum(r.report is not None and r.report.severity == s for r in reports)
            for s in ("low", "medium", "high", "critical")
        },
        "cost_usd": _stats(costs),
        "cost_unknown": sum(r.cost_usd is None for r in reports),
        "latency_seconds": _stats([r.latency_seconds for r in reports]),
        "input_tokens": _stats([float(r.usage.input_tokens) for r in reports]),
        "output_tokens": _stats([float(r.usage.output_tokens) for r in reports]),
        "tool_calls": _stats([float(r.usage.tool_calls) for r in reports]),
        "errors": sorted({r.error for r in reports if r.error})[:20],
    }


def _pct(block: dict[str, Any]) -> str:
    if block["rate"] is None:
        return "n/a (nothing cited)"
    ci = block["ci95"]
    span = f" [{100 * ci[0]:.1f}, {100 * ci[1]:.1f}]" if ci else ""
    return f"{100 * block['rate']:.1f}%{span} ({block['valid']:,} of {block['total']:,})"


def _money(s: dict[str, float] | None) -> str:
    if s is None:
        return "unknown"
    return f"mean ${s['mean']:.4f}, median ${s['median']:.4f}, total ${s['total']:.2f}"


def _secs(s: dict[str, float] | None) -> str:
    if s is None:
        return "n/a"
    return f"mean {s['mean']:.2f} s, median {s['median']:.2f} s, p95 {s['p95']:.2f} s"


def render_eval(results: dict[str, Any]) -> str:
    s, run = results["summary"], results["run"]
    lines = [
        "# Investigation agent: automatic evaluation",
        "",
        f"Provider **{run['provider']}** (model {run['model']}), {s['reports']:,} reports on "
        f"the {run['split']} alerts (top {run['budget']} user-days per day by the Phase 7 "
        f"detector). ATT&CK search mode: {run['search_mode']}. "
        f"Generated by `{run['command']}`.",
        "",
    ]
    if run["provider"] == "template":
        lines += [
            "> The template provider is not a language model: it calls the tools in a fixed "
            "order and copies their outputs into the report. Its rates check the tools, the "
            "loop and the post-check, not a model's faithfulness. Run a real provider for "
            "that (see the Phase 9 README).",
            "",
        ]
    lines += [
        "| | First draft | Final report |",
        "| --- | --- | --- |",
        f"| Passed the post-check | {s['first_draft']['passed']:,} of "
        f"{s['first_draft']['reports']:,} | {s['final']['passed']:,} of "
        f"{s['final']['reports']:,} |",
    ]
    for key, label in (
        ("event_citations", "Event-ID citation validity"),
        ("technique_citations", "ATT&CK citation validity"),
        ("numbers", "Numeric consistency"),
    ):
        lines.append(f"| {label} | {_pct(s['first_draft'][key])} | {_pct(s['final'][key])} |")
    st = s["status"]
    lines += [
        "",
        f"Final status: {st['validated']:,} validated, {st['flagged']:,} flagged (still failing "
        f"after {run['max_attempts']} attempts), {st['failed']:,} with no parsable report. "
        f"Mean attempts {s['mean_attempts']}.",
        "",
        f"Weak-signal alerts: {s['weak_signal_alerts']:,}; reported as insufficient evidence: "
        f"{s['weak_reported_insufficient']:,}. Reports saying insufficient evidence in all: "
        f"{s['reports_saying_insufficient']:,}.",
        "",
        "Severity: " + ", ".join(f"{k} {v:,}" for k, v in s["severity"].items()) + ".",
        "",
        "## Cost and latency per report",
        "",
        f"- Cost: {_money(s['cost_usd'])}"
        + (f" ({s['cost_unknown']} report(s) with an unpriced model)" if s["cost_unknown"] else ""),
        f"- Latency: {_secs(s['latency_seconds'])}",
        f"- Tool calls: mean {s['tool_calls']['mean']:.1f}"
        if s["tool_calls"]
        else "- Tool calls: n/a",
        f"- Tokens: mean {s['input_tokens']['mean']:,.0f} input, "
        f"{s['output_tokens']['mean']:,.0f} output"
        if s["input_tokens"]
        else "- Tokens: n/a",
        "",
        f"Reports on red-team user-days (evaluation only): {results['redteam_reports']}.",
        "",
        f"Run: {run['runtime_seconds']} s, peak memory {run['peak_rss_mb']} MB, "
        f"version {run['sentinelgraph_version']}, commit {run['git_commit']}.",
        "",
    ]
    if s["errors"]:
        lines += ["## Errors", ""] + [f"- {e}" for e in s["errors"]] + [""]
    return "\n".join(lines)


# --------------------------------------------------------------- labelling
def _has_labels(path: Path) -> bool:
    if not path.is_file():
        return False
    with path.open(encoding="utf-8", newline="") as f:
        return any(
            (row.get(c) or "").strip()
            for row in csv.DictReader(f)
            for c in [*LABEL_COLUMNS, "notes"]
        )


def write_label_sheet(
    reports: list[IncidentReport], sample: int, seed: int, sheet: Path
) -> tuple[Path, int]:
    """A seeded random sample of reports with empty label columns.

    Refuses to overwrite a sheet that already has labels in it.
    """
    sheet = Path(sheet)
    if _has_labels(sheet):
        raise FileExistsError(
            f"{sheet} already has labels; move it away (or pass another --label-file) first"
        )
    usable = [r for r in reports if r.report is not None]
    rng = np.random.default_rng(seed)
    n = min(sample, len(usable))
    chosen = sorted(rng.choice(len(usable), size=n, replace=False).tolist()) if n else []
    folder = sheet.with_suffix("")
    if folder.is_dir():
        shutil.rmtree(folder)
    folder.mkdir(parents=True)
    rows = []
    for i in chosen:
        r = usable[i]
        assert r.report is not None
        md = folder / f"{file_stem(r.alert_id)}.md"
        md.write_text(render_markdown(r), encoding="utf-8", newline="\n")
        rows.append(
            {
                "report_id": r.alert_id,
                "user": r.user,
                "day": r.day,
                "provider": r.provider,
                "model": r.model,
                "status": r.status,
                "severity": r.report.severity,
                "confidence": r.report.confidence,
                "insufficient_evidence": "y" if r.report.insufficient_evidence else "n",
                "techniques": " ".join(t.technique_id for t in r.report.techniques),
                "report_file": _portable_path(str(md)),
                **dict.fromkeys(LABEL_COLUMNS, ""),
                "notes": "",
            }
        )
    with sheet.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=SHEET_COLUMNS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    return sheet, len(rows)


def _wilson(yes: int, n: int) -> list[float] | None:
    if n == 0:
        return None
    z, p = 1.959964, yes / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return [round(float(centre - half), 4), round(float(centre + half), 4)]


def score_labels(sheet: Path) -> dict[str, Any]:
    """Share of "y" in each label column, with a 95% Wilson interval."""
    with Path(sheet).open(encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    out: dict[str, Any] = {"sheet": _portable_path(str(sheet)), "reports": len(rows), "columns": {}}
    for c in LABEL_COLUMNS:
        values = [(r.get(c) or "").strip().lower() for r in rows]
        yes = sum(v in YES for v in values)
        no = sum(v in NO for v in values)
        invalid = sorted({v for v in values if v and v not in YES | NO})
        n = yes + no
        out["columns"][c] = {
            "labelled": n,
            "unlabelled": sum(not v for v in values),
            "yes": yes,
            "no": no,
            "rate": round(yes / n, 4) if n else None,
            "ci95": _wilson(yes, n),
            "invalid_values": invalid,
        }
    return out


def render_labels(scores: dict[str, Any]) -> str:
    lines = [
        "# Investigation agent: human labels",
        "",
        f'From `{scores["sheet"]}` ({scores["reports"]} reports). Rate = share of "y" among '
        "labelled rows, with a 95% Wilson interval.",
        "",
        "| Column | Labelled | Yes | Rate | 95% CI |",
        "| --- | ---: | ---: | ---: | --- |",
    ]
    for c, s in scores["columns"].items():
        rate = "n/a" if s["rate"] is None else f"{100 * s['rate']:.1f}%"
        ci = "n/a" if s["ci95"] is None else f"[{100 * s['ci95'][0]:.1f}, {100 * s['ci95'][1]:.1f}]"
        lines.append(
            f"| {c} | {s['labelled']} of {scores['reports']} | {s['yes']} | {rate} | {ci} |"
        )
    bad = {c: s["invalid_values"] for c, s in scores["columns"].items() if s["invalid_values"]}
    if bad:
        lines += [
            "",
            "Values other than y/n (ignored): " + "; ".join(f"{c}: {v}" for c, v in bad.items()),
        ]
    lines.append("")
    return "\n".join(lines)


# --------------------------------------------------------------------- run
def run_agent_evaluation(
    settings: Settings,
    parquet_dir: Path,
    features_dir: Path,
    graph_dir: Path,
    attack_dir: Path,
    output_dir: Path,
    split: str = "test",
    limit: int | None = None,
    label_file: Path | None = None,
    command: str = "sentinelgraph agent-evaluate",
) -> tuple[dict[str, Path], dict[str, Any]]:
    """Write a report for every alert of ``split`` (or a seeded sample of ``limit``)."""
    from sentinelgraph.labels.redteam import load_redteam_parquet, user_day_labels

    started = time.perf_counter()
    memory = PeakMemory()
    cfg = settings.agent
    model = cfg.resolved_model()
    ctx, features, explainer = build_context(
        settings, parquet_dir, features_dir, graph_dir, attack_dir
    )
    alerts = split_alerts(settings, features, explainer, split)
    total_alerts = len(alerts)
    if limit is not None and limit < len(alerts):
        pick = np.random.default_rng(cfg.seed).choice(len(alerts), size=limit, replace=False)
        alerts = [alerts[i] for i in sorted(pick.tolist())]
    output_dir = Path(output_dir)
    report_dir = output_dir / "reports"
    if report_dir.is_dir():
        shutil.rmtree(report_dir)
    report_dir.mkdir(parents=True)
    reports: list[IncidentReport] = []
    days = sorted({a.day for a in alerts})
    for day in days:
        todays = [a for a in alerts if a.day == day]
        ctx.prefetch(day, [a.user for a in todays])
        for alert in todays:
            report = investigate(ctx, alert, make_provider(cfg))
            reports.append(report)
            stem = file_stem(alert.alert_id)
            (report_dir / f"{stem}.json").write_text(
                report.model_dump_json(indent=1) + "\n", encoding="utf-8", newline="\n"
            )
            (report_dir / f"{stem}.md").write_text(
                render_markdown(report), encoding="utf-8", newline="\n"
            )
        ctx.forget(day - cfg.timeline_max_days)
        memory.sample()
        logger.info("agent_day_done", extra=fields(day=day, reports=len(reports)))
    labels = user_day_labels(load_redteam_parquet(parquet_dir))
    positive = set(zip(labels["user"], labels["day"], strict=True))
    redteam = [r for r in reports if (r.user, r.day) in positive]
    results: dict[str, Any] = {
        "summary": summarise(reports, settings.attack.bootstrap_resamples, cfg.seed),
        "redteam_reports": f"{len(redteam)} ({sum(r.status == 'validated' for r in redteam)} "
        "validated)",
        "run": {
            "provider": cfg.provider,
            "model": model,
            "split": split,
            "alerts_in_split": total_alerts,
            "alerts_investigated": len(alerts),
            "budget": max(settings.evaluation.budgets),
            "search_mode": ctx.search_mode,
            "max_attempts": cfg.max_attempts,
            "config": cfg.model_dump(mode="json", exclude={"label_file"}),
            "command": command,
            "runtime_seconds": round(time.perf_counter() - started, 1),
            "peak_rss_mb": memory.peak_mb,
            "sentinelgraph_version": __version__,
            "git_commit": git_commit(),
        },
    }
    paths = {
        "markdown": output_dir / "agent_eval.md",
        "json": output_dir / "agent_eval.json",
        "jsonl": output_dir / "reports.jsonl",
    }
    with paths["jsonl"].open("w", encoding="utf-8", newline="\n") as f:
        for r in reports:
            f.write(r.model_dump_json() + "\n")
    if label_file is not None:
        sheet, n = write_label_sheet(reports, cfg.label_sample, cfg.seed, label_file)
        paths["labels"] = sheet
        results["labels"] = {"sheet": _portable_path(str(sheet)), "reports": n}
    paths["markdown"].write_text(render_eval(results), encoding="utf-8", newline="\n")
    paths["json"].write_text(json.dumps(results, indent=1) + "\n", encoding="utf-8", newline="\n")
    logger.info("agent_eval_written", extra=fields(**{k: str(v) for k, v in paths.items()}))
    return paths, results
