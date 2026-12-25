"""Attack-path reconstruction: chain a flagged user's anomalous edges in time order.

For a flagged user, every new (user, destination) edge on a day the user was
flagged whose link-anomaly surprise reaches a threshold is anomalous. The
threshold is a quantile of the surprise of all new edges on the days before
the reported split (skipping the very first day, which has no history to be
surprised against): no labels and no future days are involved. Each anomalous
edge is expanded to the machine-to-machine hops that used it that day, and the
hops are ordered by the first time they were used. The result is the host path
an analyst would walk: where the account came from, and where it went next.

Red-team events are used only afterwards, to measure how much of a path is
confirmed attack activity (precision) and how much of the attack the path
covers (recall).
"""

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from sentinelgraph.ingest.chunked import SECONDS_PER_DAY

HOP_COLUMNS = [
    "day",
    "time",
    "src",
    "dst",
    "events",
    "surprise",
    "rarity",
    "community",
    "novelty",
]


def surprise_threshold(
    edge_scores: pd.DataFrame, first_day: int, before_day: int, quantile: float
) -> float:
    """Quantile of new-edge surprise on days ``first_day + 1`` to ``before_day - 1``."""
    window = edge_scores[edge_scores["day"].between(first_day + 1, before_day - 1)]
    if window.empty:
        raise ValueError(f"No scored edges between day {first_day + 1} and day {before_day - 1}")
    return float(window["surprise"].quantile(quantile))


def reconstruct_path(
    user: str,
    days: list[int],
    edges: pd.DataFrame,
    edge_scores: pd.DataFrame,
    threshold: float,
    max_hops: int = 25,
) -> pd.DataFrame:
    """The user's anomalous hops on ``days``, in time order.

    Hops are machine-to-machine (``src != dst``). If there are more than
    ``max_hops``, the most surprising ones are kept.
    """
    scores = edge_scores[
        (edge_scores["user"] == user)
        & edge_scores["day"].isin(days)
        & (edge_scores["surprise"] >= threshold)
    ]
    if scores.empty:
        return pd.DataFrame(columns=HOP_COLUMNS)
    rows = edges[(edges["user"] == user) & edges["day"].isin(days)]
    hops = rows.merge(
        scores[["day", "dst", "surprise", "rarity", "community", "novelty"]],
        on=["day", "dst"],
        how="inner",
    )
    hops = hops[hops["src"] != hops["dst"]]
    hops = hops.nlargest(max_hops, "surprise", keep="first")
    hops = hops.rename(columns={"first_ts": "time"}).sort_values(["time", "src", "dst"])
    return hops[HOP_COLUMNS].reset_index(drop=True)


def path_accuracy(
    hops: pd.DataFrame, redteam: pd.DataFrame, user: str, days: list[int]
) -> dict[str, Any]:
    """How much of the path is red-team activity, and how much of it the path covers.

    Both are measured on the same days as the path, over distinct
    (day, source, destination) hops.
    """
    attack = redteam[(redteam["user"] == user) & redteam["day"].isin(days)]
    attack_hops = set(
        zip(attack["day"], attack["source_computer"], attack["destination_computer"], strict=True)
    )
    path_hops = set(zip(hops["day"], hops["src"], hops["dst"], strict=True))
    confirmed = path_hops & attack_hops
    return {
        "hops": len(path_hops),
        "redteam_hops": len(attack_hops),
        "confirmed_hops": len(confirmed),
        "precision": len(confirmed) / len(path_hops) if path_hops else None,
        "recall": len(confirmed) / len(attack_hops) if attack_hops else None,
    }


def _term(value: float) -> str:
    # The explainable terms exist only for new edges; reused ones show a dash.
    return "-" if pd.isna(value) else f"{value:.1f}"


def _clock(ts: int) -> str:
    day, rest = divmod(int(ts), SECONDS_PER_DAY)
    return f"d{day} {rest // 3600:02d}:{rest % 3600 // 60:02d}"


def render_path(
    hops: pd.DataFrame,
    title: str,
    path: Path,
    confirmed: set[tuple[int, str, str]] | None = None,
) -> Path:
    """Draw the path: hosts left to right in order of first appearance, or,
    when most hops leave one host (a fan-out), that host in the centre and the
    others around it.

    Each arrow carries its hop number; the table under the graph gives the
    time and surprise of each hop. Hops that match red-team events are drawn
    in a second colour when ``confirmed`` is given (evaluation only).
    """
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import networkx as nx

    from sentinelgraph.evaluation.comparison import (
        GRID,
        SERIES_COLORS,
        TEXT_PRIMARY,
        TEXT_SECONDARY,
    )

    confirmed = confirmed or set()
    order: list[str] = []
    for src, dst in zip(hops["src"], hops["dst"], strict=True):
        for host in (src, dst):
            if host not in order:
                order.append(host)
    sources = hops["src"].value_counts()
    star = len(order) > 3 and sources.iloc[0] >= 0.6 * len(hops)
    if star:
        # Fan-out from one host (typical of lateral movement): that host in the
        # centre, the others on a circle in order of first appearance.
        hub = str(sources.index[0])
        others = [h for h in order if h != hub]
        angles = np.linspace(np.pi / 2, np.pi / 2 - 2 * np.pi, len(others), endpoint=False)
        pos = {hub: (0.0, 0.0)}
        pos.update({h: (np.cos(a), np.sin(a)) for h, a in zip(others, angles, strict=True)})
    else:
        pos = {host: (i, (i % 3 - 1) * 0.6) for i, host in enumerate(order)}
    graph = nx.MultiDiGraph()
    graph.add_nodes_from(order)
    width = 10.0 if star else min(16.0, max(8.0, 0.75 * len(order)))
    fig, (ax, table_ax) = plt.subplots(
        2, 1, figsize=(width, 7), gridspec_kw={"height_ratios": [3, 2]}, facecolor="white"
    )
    nx.draw_networkx_nodes(
        graph,
        pos,
        ax=ax,
        node_color="white",
        edgecolors=TEXT_SECONDARY,
        node_size=900,
        linewidths=1.5,
    )
    nx.draw_networkx_labels(graph, pos, ax=ax, font_size=8, font_color=TEXT_PRIMARY)
    seen: dict[tuple[str, str], int] = {}
    records = [{str(k): v for k, v in rec.items()} for rec in hops.to_dict("records")]
    for i, row in enumerate(records, start=1):
        key = (row["src"], row["dst"])
        rad = (0.0 if star else 0.15) + 0.12 * seen.get(key, 0)
        seen[key] = seen.get(key, 0) + 1
        hit = (int(row["day"]), row["src"], row["dst"]) in confirmed
        color = SERIES_COLORS[1] if hit else SERIES_COLORS[0]
        nx.draw_networkx_edges(
            graph,
            pos,
            edgelist=[(row["src"], row["dst"])],
            ax=ax,
            width=2,
            edge_color=color,
            arrows=True,
            arrowsize=14,
            node_size=900,
            connectionstyle=f"arc3,rad={rad}",
        )
        (x0, y0), (x1, y1) = pos[row["src"]], pos[row["dst"]]
        ax.annotate(
            str(i),
            # Midpoint of matplotlib's arc3 curve: the chord midpoint moved
            # half of rad along the chord's perpendicular.
            ((x0 + x1) / 2 + rad * (y1 - y0) / 2, (y0 + y1) / 2 - rad * (x1 - x0) / 2),
            fontsize=8,
            color=TEXT_PRIMARY,
            ha="center",
            va="center",
            bbox={"boxstyle": "round,pad=0.15", "fc": "white", "ec": GRID},
        )
    ax.set_title(title, color=TEXT_PRIMARY, fontsize=11)
    ax.axis("off")
    if confirmed:
        from matplotlib.lines import Line2D

        ax.legend(
            handles=[
                Line2D([0], [0], color=SERIES_COLORS[1], lw=2, label="matches a red-team event"),
                Line2D([0], [0], color=SERIES_COLORS[0], lw=2, label="no red-team match"),
            ],
            frameon=False,
            fontsize=8,
            loc="upper left",
            labelcolor=TEXT_PRIMARY,
        )
    cells = [
        [
            str(i),
            _clock(r["time"]),
            f"{r['src']} → {r['dst']}",
            f"{r['surprise']:.1f}",
            " / ".join(_term(r[k]) for k in ("rarity", "community", "novelty")),
        ]
        for i, r in enumerate(records[:12], start=1)
    ]
    table_ax.axis("off")
    if cells:
        table = table_ax.table(
            cellText=cells,
            colLabels=["#", "time", "hop", "surprise", "rarity / community / novelty"],
            colWidths=[0.05, 0.15, 0.3, 0.12, 0.38],
            loc="upper center",
            cellLoc="left",
            colLoc="left",
        )
        table.auto_set_font_size(False)
        table.set_fontsize(8)
        for cell in table.get_celld().values():
            cell.set_edgecolor(GRID)
    if len(hops) > 12:
        table_ax.set_title(f"first 12 of {len(hops)} hops", fontsize=8, color=TEXT_SECONDARY)
    fig.tight_layout()
    path = Path(path)
    fig.savefig(path, dpi=150, facecolor="white")
    plt.close(fig)
    return path


def flagged_users(scores: pd.DataFrame, budget: int, seed: int = 0) -> pd.DataFrame:
    """Users with at least one user-day in the top ``budget`` of its day.

    ``scores`` has columns day, user, score. Ties are broken at random with
    ``seed``, as in the harness. Returns user, flagged_days, first_day, days
    (the flagged days, sorted) and max_score.
    """
    tie = np.random.default_rng(seed).random(len(scores))
    ranked = scores.assign(_tie=tie).sort_values(
        ["day", "score", "_tie"], ascending=[True, False, True]
    )
    top = ranked.groupby("day", sort=False).head(budget)
    return (
        top.groupby("user")
        .agg(
            flagged_days=("day", "nunique"),
            first_day=("day", "min"),
            days=("day", lambda d: sorted(int(x) for x in set(d))),
            max_score=("score", "max"),
        )
        .reset_index()
        .sort_values(["max_score", "user"], ascending=[False, True], ignore_index=True)
    )
