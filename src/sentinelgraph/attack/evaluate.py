"""Score ATT&CK retrieval on the gold set: Recall@5 and MRR per mode.

For each gold pair the evidence becomes a query (:func:`build_query`), each
mode ranks techniques, and a retrieved technique matches an expected one if
it is that technique or, for an expected parent, any of its sub-techniques.

* ``Recall@k``: share of the pair's expected techniques found in the top k,
  averaged over pairs.
* ``Hit@k``: share of pairs with at least one expected technique in the top k.
* ``MRR``: mean of 1 / rank of the first match (0 if none in the top
  ``candidates``).

Intervals are 95% percentile bootstraps over gold pairs; differences between
modes are paired (the same resampled pairs for both).
"""

import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from sentinelgraph import __version__
from sentinelgraph.attack.corpus import Corpus, load_corpus
from sentinelgraph.attack.query import Evidence, build_query
from sentinelgraph.attack.retriever import MODES, AttackRetriever, build_retriever
from sentinelgraph.config.settings import Settings
from sentinelgraph.evaluation.ablation import _portable_path
from sentinelgraph.utils.logging_utils import fields, get_logger
from sentinelgraph.utils.run_info import PeakMemory, git_commit

log = get_logger(__name__)
MODE_LABELS = {
    "bm25": "BM25",
    "dense": "Dense",
    "hybrid": "Hybrid (RRF)",
    "hybrid_rerank": "Hybrid + reranker",
}


def load_gold(path: Path) -> dict[str, Any]:
    data: dict[str, Any] = yaml.safe_load(path.read_text(encoding="utf-8"))
    pairs = data.get("pairs", [])
    if not pairs:
        raise ValueError(f"{path} has no gold pairs")
    ids = [p["id"] for p in pairs]
    if len(set(ids)) != len(ids):
        raise ValueError(f"{path} has duplicate pair ids")
    for p in pairs:
        p["evidence_obj"] = Evidence.from_dict(p.get("evidence", {}))
        if not p.get("expected"):
            raise ValueError(f"Gold pair {p['id']} has no expected technique")
    return data


def check_gold_ids(gold: dict[str, Any], corpus: Corpus) -> None:
    missing = sorted(
        {e for p in gold["pairs"] for e in p["expected"] if e not in corpus.techniques}
    )
    if missing:
        raise ValueError(
            "Gold techniques not in the ATT&CK corpus (revoked, deprecated or mistyped): "
            + ", ".join(missing)
        )


def matches(retrieved: str, expected: str) -> bool:
    return retrieved == expected or ("." not in expected and retrieved.startswith(expected + "."))


def pair_metrics(ranked: list[str], expected: list[str], k: int) -> dict[str, Any]:
    """Recall@k, Hit@k, reciprocal rank and first-match rank of one pair."""
    first = next((r for r, t in enumerate(ranked, 1) if any(matches(t, e) for e in expected)), None)
    found = sum(any(matches(t, e) for t in ranked[:k]) for e in expected)
    return {
        "recall": found / len(expected),
        "hit": float(found > 0),
        "rr": 1.0 / first if first else 0.0,
        "first_rank": first,
    }


def bootstrap(values: dict[str, np.ndarray], resamples: int, seed: int) -> dict[str, Any]:
    """Mean and 95% interval of each metric, and paired differences of modes."""
    rng = np.random.default_rng(seed)
    n = len(next(iter(values.values())))
    idx = rng.integers(0, n, size=(resamples, n))
    out: dict[str, Any] = {}
    for key, v in values.items():
        means = v[idx].mean(axis=1)
        out[key] = [float(v.mean()), *map(float, np.percentile(means, [2.5, 97.5]))]
    return out


def run_attack_evaluation(
    settings: Settings,
    attack_dir: Path,
    output_dir: Path,
    modes: list[str] | None = None,
    gold_file: Path | None = None,
    retriever: AttackRetriever | None = None,
) -> dict[str, Any]:
    """Evaluate the requested modes on the gold set; write retrieval.md and .json."""
    cfg = settings.attack
    started = time.perf_counter()
    memory = PeakMemory()
    modes = list(modes or MODES)
    unknown = [m for m in modes if m not in MODES]
    if unknown:
        raise ValueError(f"Unknown modes {unknown}; choose from {', '.join(MODES)}")
    corpus = retriever.corpus if retriever is not None else load_corpus(attack_dir)
    gold_path = gold_file or cfg.gold_file
    gold = load_gold(gold_path)
    check_gold_ids(gold, corpus)

    t0 = time.perf_counter()
    if retriever is None:
        retriever = build_retriever(corpus, cfg, attack_dir, dense=modes != ["bm25"])
    missing = [m for m in modes if m not in retriever.available_modes]
    if missing:
        raise RuntimeError(f"Modes {missing} need models the retriever does not have")
    index_seconds = time.perf_counter() - t0
    memory.sample()

    k = cfg.top_k
    rows: list[dict[str, Any]] = []
    per_mode: dict[str, dict[str, list[float]]] = {
        m: {"recall": [], "hit": [], "rr": []} for m in modes
    }
    latency: dict[str, list[float]] = {m: [] for m in modes}
    for pair in gold["pairs"]:
        query = build_query(pair["evidence_obj"])
        row: dict[str, Any] = {
            "id": pair["id"],
            "pattern": pair.get("pattern", ""),
            "expected": pair["expected"],
            "query": query,
            "modes": {},
        }
        for mode in modes:
            q0 = time.perf_counter()
            hits = retriever.search(query, k=cfg.candidates, mode=mode)
            latency[mode].append(time.perf_counter() - q0)
            ranked = [h.technique_id for h in hits]
            m = pair_metrics(ranked, pair["expected"], k)
            for key in ("recall", "hit", "rr"):
                per_mode[mode][key].append(m[key])
            row["modes"][mode] = {**m, "top": ranked[:k]}
        rows.append(row)
        memory.sample()

    values = {
        f"{mode}/{key}": np.asarray(v) for mode, d in per_mode.items() for key, v in d.items()
    }
    best = modes[-1]
    for mode in modes[:-1]:
        for key in ("recall", "rr"):
            values[f"{best}-{mode}/{key}"] = values[f"{best}/{key}"] - values[f"{mode}/{key}"]
    stats = bootstrap(values, cfg.bootstrap_resamples, cfg.seed)
    memory.sample()

    summary: dict[str, Any] = {
        "run": {
            "sentinelgraph_version": __version__,
            "git_commit": git_commit(),
            "attack_version": corpus.manifest.get("attack_version"),
            "bundle_sha256": corpus.manifest.get("bundle_sha256"),
            "source": corpus.manifest.get("source"),
            "techniques": corpus.manifest.get("techniques"),
            "chunks": corpus.manifest.get("chunks"),
            "embedder": getattr(retriever.embedder, "name", None),
            "reranker": getattr(retriever.reranker, "name", None),
            "gold_file": _portable_path(str(gold_path)),
            "gold_reviewed": bool(gold.get("reviewed", False)),
            "pairs": len(rows),
            "k": k,
            "candidates": cfg.candidates,
            "rerank_candidates": cfg.rerank_candidates,
            "rrf_k": cfg.rrf_k,
            "bootstrap_resamples": cfg.bootstrap_resamples,
            "index_seconds": round(index_seconds, 1),
            "runtime_seconds": round(time.perf_counter() - started, 1),
            "peak_rss_mb": memory.peak_mb,
        },
        "modes": modes,
        "metrics": stats,
        "latency_ms": {
            m: {
                "median": round(1000 * float(np.median(v)), 1),
                "p95": round(1000 * float(np.percentile(v, 95)), 1),
            }
            for m, v in latency.items()
        },
        "pairs": rows,
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "retrieval.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (output_dir / "retrieval.md").write_text(render_retrieval(summary), encoding="utf-8")
    log.info("attack_evaluation_written", extra=fields(output=str(output_dir)))
    return summary


def _ci(v: list[float]) -> str:
    return f"{v[0]:.3f} [{v[1]:.3f}, {v[2]:.3f}]"


def _diff(v: list[float]) -> str:
    return f"{v[0]:+.3f} [{v[1]:+.3f}, {v[2]:+.3f}]"


def render_retrieval(summary: dict[str, Any]) -> str:
    run, stats, modes = summary["run"], summary["metrics"], summary["modes"]
    k = run["k"]
    draft = "" if run["gold_reviewed"] else " (draft, awaiting review)"
    version = run["attack_version"] or "unknown"
    lines = [
        "# ATT&CK retrieval on the gold set",
        "",
        f"Generated by `sentinelgraph attack-evaluate`. ATT&CK Enterprise v{version} "
        f"({run['techniques']} techniques and sub-techniques, {run['chunks']} chunks; "
        f"bundle SHA-256 `{(run['bundle_sha256'] or '')[:16]}…`). Gold set: "
        f"`{run['gold_file']}`{draft}, {run['pairs']} pairs.",
        "",
        f"Embedder: `{run['embedder']}`. Reranker: `{run['reranker']}`. Fusion: reciprocal "
        f"rank fusion (k = {run['rrf_k']}) of the top {run['candidates']} techniques of each "
        f"retriever; the reranker reorders the top {run['rerank_candidates']}.",
        "",
        f"| Mode | Recall@{k} [95% CI] | Hit@{k} | MRR [95% CI] | Median latency (ms) |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for m in modes:
        lines.append(
            f"| {MODE_LABELS[m]} | {_ci(stats[f'{m}/recall'])} | "
            f"{stats[f'{m}/hit'][0]:.3f} | {_ci(stats[f'{m}/rr'])} | "
            f"{summary['latency_ms'][m]['median']:.1f} |"
        )
    best = modes[-1]
    if len(modes) > 1:
        lines += [
            "",
            f"Paired differences, {MODE_LABELS[best]} minus each mode (95% bootstrap over pairs):",
            "",
            f"| Mode | Recall@{k} | MRR |",
            "| --- | ---: | ---: |",
        ]
        for m in modes[:-1]:
            lines.append(
                f"| {MODE_LABELS[m]} | {_diff(stats[f'{best}-{m}/recall'])} | "
                f"{_diff(stats[f'{best}-{m}/rr'])} |"
            )
    lines += [
        "",
        f"Recall@{k}: share of a pair's expected techniques in the top {k}, averaged. "
        f"Hit@{k}: share of pairs with at least one. MRR: mean reciprocal rank of the first "
        f"expected technique (0 if not in the top {run['candidates']}). An expected technique "
        "is matched by itself or, for a parent, by any of its sub-techniques.",
        "",
        "## Per pair",
        "",
        "Rank of the first expected technique in each mode (- = not in the top "
        f"{run['candidates']}), and the top {k} of {MODE_LABELS[best]}.",
        "",
        "| Pair | Pattern | Expected | "
        + " | ".join(MODE_LABELS[m] for m in modes)
        + f" | Top {k} |",
        "| --- | --- | --- | " + " | ".join("---:" for _ in modes) + " | --- |",
    ]
    for row in summary["pairs"]:
        ranks = [row["modes"][m]["first_rank"] for m in modes]
        lines.append(
            f"| {row['id']} | {row['pattern']} | {', '.join(row['expected'])} | "
            + " | ".join(str(r) if r else "-" for r in ranks)
            + f" | {', '.join(row['modes'][best]['top'])} |"
        )
    lines += ["", "## Queries", "", "Built from each pair's evidence by `build_query`.", ""]
    for row in summary["pairs"]:
        lines.append(f"- **{row['id']}**: {row['query']}")
    lines += [
        "",
        f"Runtime {run['runtime_seconds']} s (index and models {run['index_seconds']} s), "
        f"peak memory {run['peak_rss_mb'] / 1024:.2f} GB.",
        "",
    ]
    return "\n".join(lines)
