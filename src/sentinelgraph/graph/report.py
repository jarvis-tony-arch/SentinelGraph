"""Attack-path report: paths for the users the graph detector flags.

Users are flagged by the link-anomaly score with the same per-day budget as
the harness (the largest configured budget). The report draws the path of the
``top_n`` most suspicious flagged users, plus every flagged red-team user, so
both hits and false alarms are visible. Labels decide nothing here: they only
mark which flagged users were red team and how accurate each path is.
"""

import json
import re
import time
from pathlib import Path
from typing import Any

import pandas as pd

from sentinelgraph.config.settings import Settings
from sentinelgraph.graph.build import EDGE_SCORES_FILE, EDGES_FILE, ensure_graph
from sentinelgraph.graph.paths import (
    flagged_users,
    path_accuracy,
    reconstruct_path,
    render_path,
    surprise_threshold,
)
from sentinelgraph.labels.redteam import load_redteam_parquet
from sentinelgraph.utils.logging_utils import fields, get_logger

logger = get_logger(__name__)


def _safe(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]", "_", name)


def _days(first: int, last: int) -> str:
    return f"day {first}" if first == last else f"days {first}-{last}"


def redteam_visibility(
    redteam: pd.DataFrame,
    edge_scores: pd.DataFrame,
    days: list[int] | tuple[int, int],
    threshold: float,
) -> dict[str, int]:
    """How many red-team hops in the window the link model can see at all.

    The model scores only new user->destination edges, so a red-team hop over
    an edge the user already had is invisible to it, however suspicious.
    """
    hops = redteam[redteam["day"].between(*days)]
    hops = hops[hops["source_computer"] != hops["destination_computer"]]
    hops = hops.drop_duplicates(["day", "user", "source_computer", "destination_computer"])
    scored = hops.merge(
        edge_scores[["day", "user", "dst", "surprise"]],
        left_on=["day", "user", "destination_computer"],
        right_on=["day", "user", "dst"],
        how="inner",
    )
    return {
        "redteam_hops": len(hops),
        "redteam_hops_on_new_edges": len(scored),
        "redteam_hops_above_threshold": int((scored["surprise"] >= threshold).sum()),
    }


def run_attack_paths(
    settings: Settings,
    parquet_dir: Path,
    graph_dir: Path,
    output_dir: Path,
    split: str = "test",
    top_n: int = 10,
    rebuild: bool = False,
) -> tuple[dict[str, Path], dict[str, Any]]:
    """Reconstruct, draw and check attack paths; write a markdown summary."""
    started = time.perf_counter()
    cfg, ev = settings.graph, settings.evaluation
    if split not in ev.splits or split == "fit":
        raise ValueError(f"split must be one of {[s for s in ev.splits if s != 'fit']}")
    first, last = ev.splits["fit"][0], ev.splits["test"][1]
    graph_path = ensure_graph(parquet_dir, graph_dir, first, last, ev.population, cfg, rebuild)
    edges = pd.read_parquet(graph_dir / EDGES_FILE)
    edge_scores = pd.read_parquet(graph_dir / EDGE_SCORES_FILE)
    graph = pd.read_parquet(graph_path, columns=["day", "user", "link_surprise_max"])
    days = ev.splits[split]
    threshold = surprise_threshold(edge_scores, first, days[0], cfg.path_edge_quantile)
    in_split = graph[graph["day"].between(*days)].rename(columns={"link_surprise_max": "score"})
    budget = max(ev.budgets)
    flagged = flagged_users(in_split, budget, seed=ev.seeds[0])
    redteam = load_redteam_parquet(parquet_dir)
    # Red-team users with scored activity in the split (others cannot be flagged).
    attackers = set(redteam.loc[redteam["day"].between(*days), "user"]) & set(in_split["user"])
    flagged["redteam"] = flagged["user"].isin(attackers)
    chosen = flagged.head(top_n)
    chosen = pd.concat(
        [chosen, flagged[flagged["redteam"] & ~flagged["user"].isin(chosen["user"])]]
    )

    output_dir = Path(output_dir)
    image_dir = output_dir / "attack_paths"
    image_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for record in chosen.to_dict("records"):
        user = str(record["user"])
        flagged_on = [int(x) for x in record["days"]]
        hops = reconstruct_path(user, flagged_on, edges, edge_scores, threshold, cfg.path_max_edges)
        accuracy = path_accuracy(hops, redteam, user, flagged_on)
        attack = redteam[(redteam["user"] == user) & redteam["day"].isin(flagged_on)]
        confirmed = set(
            zip(
                attack["day"],
                attack["source_computer"],
                attack["destination_computer"],
                strict=True,
            )
        )
        image = None
        if len(hops):
            label = "red team" if record["redteam"] else "not red team"
            image = render_path(
                hops,
                f"{user} ({label}), flagged on {_days(min(flagged_on), max(flagged_on))}: "
                f"{len(hops)} anomalous hops",
                image_dir / f"{_safe(user)}.png",
                confirmed,
            )
        rows.append(
            {
                "user": user,
                "redteam": bool(record["redteam"]),
                "flagged_days": int(record["flagged_days"]),
                "days": flagged_on,
                "first_flagged_day": int(record["first_day"]),
                "max_score": float(record["max_score"]),
                **accuracy,
                "image": image.name if image else None,
            }
        )
    flagged_red = int(flagged["redteam"].sum())
    with_path = [r for r in rows if r["redteam"] and r["hops"]]
    # Recall needs red-team hops on the flagged days; a red-team user can be
    # flagged on a day without attack activity.
    with_attack = [r for r in with_path if r["recall"] is not None]

    def mean(values: list[float]) -> float | None:
        return sum(values) / len(values) if values else None

    summary = {
        "split": split,
        "days": list(days),
        "budget_per_day": budget,
        "surprise_threshold": threshold,
        "threshold_rule": f"quantile {cfg.path_edge_quantile} of new-edge surprise on days "
        f"{first + 1}-{days[0] - 1}, before the split",
        "flagged_users": len(flagged),
        "redteam_users_in_split": len(attackers),
        "flagged_redteam_users": flagged_red,
        "flagged_redteam_users_with_path": len(with_path),
        "paths_on_attack_days": len(with_attack),
        "mean_precision": mean([r["precision"] for r in with_path]),
        "mean_recall": mean([r["recall"] for r in with_attack]),
        **redteam_visibility(redteam, edge_scores, days, threshold),
        "runtime_seconds": round(time.perf_counter() - started, 1),
        "users": rows,
    }
    paths = {"json": output_dir / "attack_paths.json", "markdown": output_dir / "attack_paths.md"}
    paths["json"].write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8", newline="\n")
    paths["markdown"].write_text(render_attack_paths(summary), encoding="utf-8", newline="\n")
    logger.info("attack_paths_written", extra=fields(users=len(rows), path=output_dir))
    return paths, summary


def render_attack_paths(summary: dict[str, Any]) -> str:
    """Markdown table of the drawn paths."""
    first, last = summary["days"]

    def pct(value: float | None) -> str:
        return "n/a" if value is None else f"{value:.0%}"

    lines = [
        "# Attack paths",
        "",
        f"Generated by `sentinelgraph attack-paths`. {summary['split'].capitalize()} split, "
        f"{_days(first, last)}. A user is flagged when one of their user-days is in the top "
        f"{summary['budget_per_day']} of its day by link-anomaly score. A hop is anomalous when "
        f"its surprise is at least {summary['surprise_threshold']:.2f} "
        f"({summary['threshold_rule']}).",
        "",
        f"{summary['flagged_users']} users flagged; {summary['flagged_redteam_users']} of the "
        f"{summary['redteam_users_in_split']} red-team users in the split are among them, "
        f"{summary['flagged_redteam_users_with_path']} with a reconstructed path. On those "
        f"paths, {pct(summary['mean_precision'])} of hops match red-team events on average "
        f"(precision). The {summary['paths_on_attack_days']} paths on days with red-team "
        f"activity cover {pct(summary['mean_recall'])} of that activity on average (recall).",
        "",
        f"The link model scores only new user-to-host edges. Of the "
        f"{summary['redteam_hops']} distinct red-team hops in the split, "
        f"{summary['redteam_hops_on_new_edges']} are on such an edge and "
        f"{summary['redteam_hops_above_threshold']} reach the threshold. Only those can appear "
        "on a path: the others reuse an edge the user already had or score below it.",
        "",
        "| User | Red team | Flagged days | Max score | Hops | Confirmed | Precision | Recall "
        "| Image |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |",
    ]
    for r in summary["users"]:
        image = f"[png](attack_paths/{r['image']})" if r["image"] else "no anomalous hops"
        lines.append(
            f"| {r['user']} | {'yes' if r['redteam'] else 'no'} | {r['flagged_days']} "
            f"| {r['max_score']:.2f} | {r['hops']} | {r['confirmed_hops']} "
            f"| {pct(r['precision'])} | {pct(r['recall'])} | {image} |"
        )
    lines.append("")
    return "\n".join(lines)
