"""Time-windowed authentication graphs, graph features and the link-anomaly model.

For each day ``d`` (in order), the graphs are those of days strictly before
``d``. Today's edges are scored against them, then added. No row can see the
future: a test rebuilds with fewer days and compares.

History kept from earlier days:

* user -> host graph: which hosts each user reached, on how many days.
* host -> host graph (``src != dst``): directed, weighted by the number of
  (user, day) uses of each edge.
* PageRank of every host on the host graph, recomputed every day (sparse power
  iteration; a few milliseconds for LANL's ~17k hosts).
* Louvain communities of the host graph, recomputed from history every
  ``community_refresh_days`` (and on the first day that has any history).
  NetworkX's Louvain takes seconds here, so daily refreshes are not needed.

Graph features per user-day (security rationale in brackets):

* ``degree_change``: hosts reached today minus the user's daily average
  [lateral movement suddenly widens an account's footprint].
* ``new_host_edges``: machine-to-machine edges this user used today that nobody
  ever used before [a new path through the network].
* ``pagerank_shift``: mean log PageRank of today's destinations minus that of
  the user's usual destinations [attackers move toward important servers].
* ``new_edge_max_pagerank``: highest PageRank percentile among hosts the user
  reached for the first time [new paths toward high-centrality hosts].
* ``two_hop_reach_growth``: new destinations more than two hops from anything
  the user touched before, ignoring hubs as stepping stones [a jump, not a
  neighbour of the user's usual machines].
* ``community_crossings``: new destinations in a Louvain community the user
  never entered [crossing an organisational boundary].
* ``link_surprise_max`` and ``link_surprise_top3``: the link-anomaly score of
  the day's most surprising new edge, and the sum of the top three.

Link-anomaly model, for each new (user, destination) edge:

    surprise = rarity + community + novelty
             = -log P(host is used)  -log P(user enters that community)
               -log P(user forms a new edge)

This is the negative log of the product "edge rarity x community distance x
user novelty", so each term is a factor in that product and can be reported
on its own as the explanation:

* rarity: (users who ever reached the host + 1) / (users seen + 2).
* community: the share of the user's earlier host-days in the destination's
  community, smoothed by ``community_alpha`` over the known communities.
* novelty: (new edges the user formed before + 1) / (edges before + 2), not
  counting the user's first active day, when every edge is new by definition.
  A user who always explores (an admin) is less surprising than one who never
  does.

No labels are used anywhere in this module.
"""

import time
from dataclasses import dataclass, field
from typing import Any

import networkx as nx
import numpy as np
import pandas as pd
import scipy.sparse as sp

from sentinelgraph.config.settings import GraphConfig
from sentinelgraph.features.daily import Encoder
from sentinelgraph.utils.logging_utils import fields, get_logger

logger = get_logger(__name__)

GRAPH_FEATURES = [
    "degree_change",
    "new_host_edges",
    "pagerank_shift",
    "new_edge_max_pagerank",
    "two_hop_reach_growth",
    "community_crossings",
    "link_surprise_max",
    "link_surprise_top3",
]
EDGE_SCORE_COLUMNS = [
    "day",
    "user",
    "dst",
    "first_ts",
    "events",
    "surprise",
    "rarity",
    "community",
    "novelty",
]
_HOST_BITS = 20
_HOST_MASK = (1 << _HOST_BITS) - 1
UNKNOWN_COMMUNITY = -1


def _grow(array: np.ndarray, size: int, fill: float = 0) -> np.ndarray:
    if len(array) >= size:
        return array
    pad = np.full(size - len(array), fill, dtype=array.dtype)
    return np.concatenate([array, pad])


def _sum_by_key(keys: np.ndarray, values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    if not len(keys):
        return keys.astype(np.int64), values.astype(np.int64)
    order = np.argsort(keys, kind="stable")
    keys, values = keys[order], values[order]
    starts = np.r_[0, np.flatnonzero(np.diff(keys)) + 1]
    return keys[starts], np.add.reduceat(values, starts)


def pagerank(
    src: np.ndarray, dst: np.ndarray, weight: np.ndarray, n: int, damping: float
) -> np.ndarray:
    """Weighted PageRank by power iteration on a sparse matrix.

    Rank mass from hosts with no outgoing edges is spread evenly, as in
    NetworkX; a test checks the two agree.
    """
    if n == 0:
        return np.empty(0)
    matrix = sp.csr_matrix((weight.astype(float), (src, dst)), shape=(n, n))
    out = np.asarray(matrix.sum(axis=1)).ravel()
    inv = np.divide(1.0, out, out=np.zeros(n), where=out > 0)
    transition = sp.diags(inv) @ matrix
    rank = np.full(n, 1.0 / n)
    dangling = out == 0
    for _ in range(200):
        new = damping * (transition.T @ rank + rank[dangling].sum() / n) + (1 - damping) / n
        if np.abs(new - rank).sum() < 1e-12 * n:
            rank = new
            break
        rank = new
    result: np.ndarray = rank / rank.sum()
    return result


@dataclass
class _History:
    """Everything carried over from earlier days."""

    # user -> host: keys user << HOST_BITS | host, value = days used
    pair_keys: np.ndarray = field(default_factory=lambda: np.empty(0, dtype=np.int64))
    pair_days: np.ndarray = field(default_factory=lambda: np.empty(0, dtype=np.int64))
    # host -> host (src != dst): keys src << HOST_BITS | dst, value = (user, day) uses
    host_keys: np.ndarray = field(default_factory=lambda: np.empty(0, dtype=np.int64))
    host_weight: np.ndarray = field(default_factory=lambda: np.empty(0, dtype=np.int64))
    host_users: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.int64))
    users_seen: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=bool))
    edge_days: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.int64))
    # Edges and new edges after each user's first active day (for novelty).
    later_edges: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.int64))
    new_edges: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.int64))
    active_days: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.int64))
    community: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.int64))
    n_communities: int = 0
    days_seen: int = 0
    last_refresh: int | None = None


@dataclass
class GraphDay:
    """One day's output: graph features per user and scores of new edges."""

    features: pd.DataFrame
    edge_scores: pd.DataFrame
    stats: dict[str, Any]


class GraphBuilder:
    """Feed days in order with :meth:`add_day`; each call returns that day's rows."""

    def __init__(self, cfg: GraphConfig | None = None) -> None:
        self.cfg = cfg or GraphConfig()
        self.users = Encoder(2**31, "users")
        self.hosts = Encoder(2**_HOST_BITS, "computers")
        self.history = _History()

    # ------------------------------------------------------------------ #
    # History-derived views
    # ------------------------------------------------------------------ #
    def _host_arrays(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        h = self.history
        return h.host_keys >> _HOST_BITS, h.host_keys & _HOST_MASK, h.host_weight

    def _pagerank(self, n_hosts: int) -> np.ndarray:
        src, dst, weight = self._host_arrays()
        if not len(src):
            return np.full(n_hosts, 1.0 / max(n_hosts, 1))
        return pagerank(src, dst, weight, n_hosts, self.cfg.pagerank_damping)

    def _refresh_communities(self, n_hosts: int) -> None:
        """Louvain on the undirected host graph of earlier days."""
        h = self.history
        src, dst, weight = self._host_arrays()
        graph = nx.Graph()
        lo, hi = np.minimum(src, dst), np.maximum(src, dst)
        und_keys, und_weight = _sum_by_key((lo << _HOST_BITS) | hi, weight)
        graph.add_weighted_edges_from(
            zip(
                (und_keys >> _HOST_BITS).tolist(),
                (und_keys & _HOST_MASK).tolist(),
                und_weight.astype(float).tolist(),
                strict=True,
            )
        )
        community = np.full(n_hosts, UNKNOWN_COMMUNITY, dtype=np.int64)
        groups = nx.community.louvain_communities(
            graph, weight="weight", resolution=self.cfg.louvain_resolution, seed=0
        )
        # Number communities by their smallest host code, so ids are stable.
        for cid, members in enumerate(sorted(groups, key=min)):
            community[list(members)] = cid
        h.community = community
        h.n_communities = len(groups)

    def _adjacency(self, n_hosts: int) -> sp.csr_matrix:
        src, dst, _ = self._host_arrays()
        ones = np.ones(len(src), dtype=bool)
        adj = sp.csr_matrix((ones, (src, dst)), shape=(n_hosts, n_hosts))
        return (adj + adj.T).astype(bool).tocsr()

    # ------------------------------------------------------------------ #
    # One day
    # ------------------------------------------------------------------ #
    def add_day(self, day: int, edges: pd.DataFrame) -> GraphDay:
        """Score ``edges`` (one day, from :func:`daily_edges`) against history."""
        started = time.perf_counter()
        cfg, h = self.cfg, self.history
        u = self.users.encode(edges["user"])
        s = self.hosts.encode(edges["src"])
        d = self.hosts.encode(edges["dst"])
        n_users, n_hosts = len(self.users), len(self.hosts)
        h.host_users = _grow(h.host_users, n_hosts)
        h.community = _grow(h.community, n_hosts, fill=UNKNOWN_COMMUNITY)
        for name in ("users_seen", "edge_days", "later_edges", "new_edges", "active_days"):
            setattr(h, name, _grow(getattr(h, name), n_users))

        has_history = h.days_seen > 0
        refresh = has_history and (
            h.last_refresh is None or h.days_seen - h.last_refresh >= cfg.community_refresh_days
        )
        if refresh:
            self._refresh_communities(n_hosts)
            h.last_refresh = h.days_seen
        rank = self._pagerank(n_hosts)
        known = np.zeros(n_hosts, dtype=bool)
        src_h, dst_h, _ = self._host_arrays()
        known[src_h] = True
        known[dst_h] = True
        floor = rank[known].min() if known.any() else 1.0 / max(n_hosts, 1)
        rank = np.where(known, rank, floor)
        log_rank = np.log(rank)
        # Percentile of each host's PageRank among hosts in the history graph.
        percentile = np.zeros(n_hosts)
        if known.any():
            order = np.argsort(rank[known], kind="stable")
            pct = np.empty(len(order))
            pct[order] = (np.arange(len(order)) + 1) / len(order)
            percentile[np.flatnonzero(known)] = pct

        # Today's user -> host pairs (any source).
        pair = (u << _HOST_BITS) | d
        pairs = pd.DataFrame(
            {"key": pair, "first_ts": edges["first_ts"], "events": edges["events"]}
        )
        today = pairs.groupby("key", sort=True).agg(
            first_ts=("first_ts", "min"), events=("events", "sum")
        )
        keys = today.index.to_numpy(dtype=np.int64)
        pu, pd_ = keys >> _HOST_BITS, keys & _HOST_MASK
        new = ~np.isin(keys, h.pair_keys)

        active = np.unique(u)
        out = {name: np.zeros(n_users) for name in GRAPH_FEATURES}

        # degree_change
        degree = np.bincount(pu, minlength=n_users).astype(float)
        usual = np.divide(
            h.edge_days, h.active_days, out=np.zeros(n_users), where=h.active_days > 0
        )
        out["degree_change"] = np.where(h.active_days > 0, degree - usual, 0.0)

        # new_host_edges: host->host edges nobody used before
        moving = s != d
        hh = (s[moving] << _HOST_BITS) | d[moving]
        user_hh = np.unique((u[moving] << 2 * _HOST_BITS) | hh) if moving.any() else hh
        hh_of = user_hh & ((1 << 2 * _HOST_BITS) - 1)
        unseen = ~np.isin(hh_of, h.host_keys)
        out["new_host_edges"] = np.bincount(
            user_hh[unseen] >> 2 * _HOST_BITS, minlength=n_users
        ).astype(float)

        # pagerank_shift: today's destinations vs the user's usual destinations
        today_mean = np.bincount(pu, weights=log_rank[pd_], minlength=n_users)
        today_mean = np.divide(today_mean, degree, out=np.zeros(n_users), where=degree > 0)
        hist_u, hist_h = h.pair_keys >> _HOST_BITS, h.pair_keys & _HOST_MASK
        hist_w = h.pair_days.astype(float)
        hist_sum = np.bincount(hist_u, weights=hist_w * log_rank[hist_h], minlength=n_users)
        hist_n = np.bincount(hist_u, weights=hist_w, minlength=n_users)
        hist_mean = np.divide(hist_sum, hist_n, out=np.zeros(n_users), where=hist_n > 0)
        out["pagerank_shift"] = np.where(hist_n > 0, today_mean - hist_mean, 0.0)

        # Per new edge: PageRank, 2-hop reach, community, surprise
        nu, nd = pu[new], pd_[new]
        if len(nu):
            np.maximum.at(out["new_edge_max_pagerank"], nu, percentile[nd])
            outside = self._outside_two_hops(nu, nd, n_users, n_hosts)
            np.add.at(out["two_hop_reach_growth"], nu, outside.astype(float))
        rarity, community_term, novelty, crossing = self._link_terms(nu, nd, n_users)
        if len(nu):
            np.add.at(out["community_crossings"], nu, crossing.astype(float))
        surprise = rarity + community_term + novelty
        if len(nu):
            np.maximum.at(out["link_surprise_max"], nu, surprise)
            top3 = (
                pd.DataFrame({"u": nu, "s": surprise})
                .sort_values("s", ascending=False)
                .groupby("u")
                .head(3)
                .groupby("u")["s"]
                .sum()
            )
            out["link_surprise_top3"][top3.index.to_numpy()] = top3.to_numpy()

        names = self.users.names()
        features = pd.DataFrame({"day": day, "user": names[active]})
        for name in GRAPH_FEATURES:
            features[name] = out[name][active].astype(float)
        features = features.sort_values("user", ignore_index=True)
        host_names = self.hosts.names()
        edge_scores = pd.DataFrame(
            {
                "day": day,
                "user": names[nu],
                "dst": host_names[nd],
                "first_ts": today["first_ts"].to_numpy()[new].astype("int64"),
                "events": today["events"].to_numpy()[new].astype("int64"),
                "surprise": surprise,
                "rarity": rarity,
                "community": community_term,
                "novelty": novelty,
            }
        )[EDGE_SCORE_COLUMNS]

        stats: dict[str, Any] = {
            "day": day,
            "users": len(active),
            "pairs": len(keys),
            "new_pairs": int(new.sum()),
            "history_host_edges": len(h.host_keys),
            "communities": h.n_communities,
            "communities_refreshed": refresh,
        }
        self._update_history(u, s, d, keys, new, degree, active)
        stats["seconds"] = round(time.perf_counter() - started, 2)
        logger.info("graph_day_done", extra=fields(**stats))
        return GraphDay(features, edge_scores, stats)

    def _outside_two_hops(
        self, nu: np.ndarray, nd: np.ndarray, n_users: int, n_hosts: int
    ) -> np.ndarray:
        """True where a new destination is more than 2 hops from the user's hosts.

        Hubs (the top ``hub_share`` of hosts by degree) are never expanded as
        stepping stones; otherwise a domain controller puts every host within
        two hops of every user.
        """
        h = self.history
        if not len(h.host_keys):
            return np.ones(len(nu), dtype=bool)
        adj = self._adjacency(n_hosts)
        degree = np.asarray(adj.sum(axis=1)).ravel()
        n_hubs = int(np.ceil(self.cfg.hub_share * np.count_nonzero(degree)))
        expandable = np.ones(n_hosts)
        if n_hubs:
            expandable[np.argsort(-degree, kind="stable")[:n_hubs]] = 0
        stepping = sp.diags(expandable) @ adj  # rows of hubs emptied
        rows = np.unique(nu)
        index = np.full(n_users, -1)
        index[rows] = np.arange(len(rows))
        hu, hh = h.pair_keys >> _HOST_BITS, h.pair_keys & _HOST_MASK
        keep = np.isin(hu, rows)
        touched = sp.csr_matrix(
            (np.ones(keep.sum()), (index[hu[keep]], hh[keep])), shape=(len(rows), n_hosts)
        )
        one_hop = (touched @ stepping).astype(bool).tocsr()  # N(user's non-hub hosts)
        rows_u = index[nu]
        within_1 = np.asarray((touched + one_hop).astype(bool).tocsr()[rows_u, nd]).ravel()
        # Two hops: some non-hub host one hop away is adjacent to the destination.
        # Only the columns of today's new destinations are computed.
        targets, column = np.unique(nd, return_inverse=True)
        two_hop = (one_hop @ stepping[:, targets]).tocsr()
        within_2 = np.asarray(two_hop[rows_u, column]).ravel() > 0
        inside = within_1.astype(bool) | within_2
        return ~inside

    def _link_terms(
        self, nu: np.ndarray, nd: np.ndarray, n_users: int
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """The three -log terms of the link-anomaly score, and community crossings."""
        h, alpha = self.history, self.cfg.community_alpha
        users_seen = int(h.users_seen.sum())
        rarity = -np.log((h.host_users[nd] + 1) / (users_seen + 2))
        novelty = -np.log((h.new_edges[nu] + 1) / (h.later_edges[nu] + 2))
        dst_comm = h.community[nd]
        hist_u, hist_h = h.pair_keys >> _HOST_BITS, h.pair_keys & _HOST_MASK
        hist_c = h.community[hist_h] if len(hist_h) else hist_h
        k = h.n_communities + 1  # + the "unknown" bucket for new hosts
        uc = pd.Series(h.pair_days).groupby([hist_u, hist_c]).sum() if len(hist_u) else None
        totals = np.bincount(hist_u, weights=h.pair_days, minlength=n_users)
        in_comm = np.zeros(len(nu))
        if uc is not None and len(nu):
            lookup = pd.MultiIndex.from_arrays([nu, dst_comm])
            in_comm = np.array(uc.reindex(lookup).fillna(0).to_numpy(dtype=float))
            in_comm[dst_comm == UNKNOWN_COMMUNITY] = 0.0
        community = -np.log((in_comm + alpha) / (totals[nu] + alpha * k))
        crossing = in_comm == 0
        return rarity, community, novelty, crossing

    def _update_history(
        self,
        u: np.ndarray,
        s: np.ndarray,
        d: np.ndarray,
        keys: np.ndarray,
        new: np.ndarray,
        degree: np.ndarray,
        active: np.ndarray,
    ) -> None:
        """Fold today into the history, after today's rows are final."""
        h = self.history
        np.add.at(h.host_users, keys[new] & _HOST_MASK, 1)
        h.users_seen[active] = True
        h.pair_keys, h.pair_days = _sum_by_key(
            np.concatenate([h.pair_keys, keys]),
            np.concatenate([h.pair_days, np.ones(len(keys), dtype=np.int64)]),
        )
        moving = s != d
        user_hh = np.unique((u[moving] << 2 * _HOST_BITS) | (s[moving] << _HOST_BITS) | d[moving])
        hh = user_hh & ((1 << 2 * _HOST_BITS) - 1)
        h.host_keys, h.host_weight = _sum_by_key(
            np.concatenate([h.host_keys, hh]),
            np.concatenate([h.host_weight, np.ones(len(hh), dtype=np.int64)]),
        )
        returning = h.active_days > 0  # not the user's first day
        h.edge_days += degree.astype(np.int64)
        h.later_edges += np.where(returning, degree, 0).astype(np.int64)
        new_users = keys[new] >> _HOST_BITS
        np.add.at(h.new_edges, new_users[returning[new_users]], 1)
        h.active_days[active] += 1
        h.days_seen += 1
