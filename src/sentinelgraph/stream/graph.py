"""Rolling graph state: score each new (user, host) edge the moment it appears.

The Phase 5 link-anomaly score of a new edge (rarity of the host, the user's
habit of opening new edges, and how far the host is from the user's usual
communities) depends only on the graph of earlier days. So the scorer can
compute it for the first event of every new edge, during the day, with the
history held by a :class:`GraphBuilder`. An edge whose surprise reaches the
attack-path threshold is an anomalous hop.

The day's edges are aggregated as events arrive; at the end of the day they
go through ``GraphBuilder.add_day`` exactly as in batch, which also updates
the history for the next day (the community refresh that ``add_day`` would do
first is done at the start of the day instead, before any edge is scored).
The builder's encoders only grow there, in the batch order, so the history
stays identical to the batch build.
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd

from sentinelgraph.features.daily import HOST_BITS, BatchCodes, FeatureBuilder
from sentinelgraph.graph.builder import UNKNOWN_COMMUNITY, GraphBuilder, GraphDay
from sentinelgraph.graph.edges import EDGE_COLUMNS

_FB_MASK = (1 << HOST_BITS) - 1
_GB_BITS = 20


@dataclass
class Hop:
    """An anomalous new edge seen during the day."""

    user: int  # feature-builder user code
    src: str
    dst: str
    ts: int
    surprise: float


def _lookup(names: np.ndarray, codes: dict[str, int]) -> np.ndarray:
    get = codes.get
    return np.fromiter((get(n, -1) for n in names.tolist()), dtype=np.int64, count=len(names))


class IntradayGraph:
    """New-edge surprise and the day's edge aggregate, for one day."""

    def __init__(
        self, graph: GraphBuilder, features: FeatureBuilder, day: int, threshold: float
    ) -> None:
        self.graph = graph
        self.features = features
        self.day = day
        self.threshold = threshold
        h = graph.history
        # add_day refreshes the communities before scoring a day; do it now instead,
        # so new edges are scored against the same communities (add_day then skips it).
        cfg = graph.cfg
        if h.days_seen > 0 and (
            h.last_refresh is None or h.days_seen - h.last_refresh >= cfg.community_refresh_days
        ):
            graph._refresh_communities(len(graph.hosts))
            h.last_refresh = h.days_seen
        self._users_seen = int(h.users_seen.sum())
        hist_u, hist_h = h.pair_keys >> _GB_BITS, h.pair_keys & ((1 << _GB_BITS) - 1)
        n_users = len(graph.users)
        self._totals = np.bincount(hist_u, weights=h.pair_days, minlength=n_users).astype(float)
        self._k = h.n_communities + 1
        self._stride = self._k + 2
        if len(hist_u):
            hist_c = h.community[hist_h]
            grouped = pd.Series(h.pair_days).groupby([hist_u, hist_c]).sum()
            gu = grouped.index.get_level_values(0).to_numpy(dtype=np.int64)
            gc = grouped.index.get_level_values(1).to_numpy(dtype=np.int64)
            keys = gu * self._stride + (gc + 1)
            order = np.argsort(keys)
            self._uc_keys = keys[order]
            self._uc_days = grouped.to_numpy(dtype=float)[order]
        else:
            self._uc_keys = np.empty(0, dtype=np.int64)
            self._uc_days = np.empty(0)
        self._umap = np.empty(0, dtype=np.int64)
        self._hmap = np.empty(0, dtype=np.int64)
        self._edge_parts: list[np.ndarray] = []
        self._rows = 0
        self.hops: dict[int, list[Hop]] = {}
        self.scored: list[tuple[int, int, float]] = []  # (fb user, fb dst, surprise)

    def _maps(self) -> tuple[np.ndarray, np.ndarray]:
        """Feature-builder codes -> graph-builder codes (-1: not in the graph yet)."""
        fb = self.features
        if len(self._umap) < len(fb.users):
            self._umap = _lookup(fb.users.names(), self.graph.users.codes)
        if len(self._hmap) < len(fb.hosts):
            self._hmap = _lookup(fb.hosts.names(), self.graph.hosts.codes)
        return self._umap, self._hmap

    def surprise(self, fu: np.ndarray, fd: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """(is a new edge, surprise) for (user, destination) pairs first seen today."""
        h, cfg = self.graph.history, self.graph.cfg
        umap, hmap = self._maps()
        gu, gd = umap[fu], hmap[fd]
        known = (gu >= 0) & (gd >= 0)
        new = np.ones(len(fu), dtype=bool)
        if len(h.pair_keys) and known.any():
            keys = (gu[known] << _GB_BITS) | gd[known]
            idx = np.searchsorted(h.pair_keys, keys)
            idx[idx == len(h.pair_keys)] = 0
            new[np.flatnonzero(known)] = h.pair_keys[idx] != keys
        u_ok, d_ok = gu >= 0, gd >= 0
        gu0, gd0 = np.where(u_ok, gu, 0), np.where(d_ok, gd, 0)
        host_users = np.where(d_ok, h.host_users[gd0] if len(h.host_users) else 0, 0)
        rarity = -np.log((host_users + 1) / (self._users_seen + 2))
        new_edges = np.where(u_ok, h.new_edges[gu0] if len(h.new_edges) else 0, 0)
        later = np.where(u_ok, h.later_edges[gu0] if len(h.later_edges) else 0, 0)
        novelty = -np.log((new_edges + 1) / (later + 2))
        comm = np.where(d_ok, h.community[gd0] if len(h.community) else 0, UNKNOWN_COMMUNITY)
        in_comm = np.zeros(len(fu))
        if len(self._uc_keys):
            keys = gu0 * self._stride + (comm + 1)
            idx = np.searchsorted(self._uc_keys, keys)
            idx[idx == len(self._uc_keys)] = 0
            hit = (self._uc_keys[idx] == keys) & u_ok
            in_comm[hit] = self._uc_days[idx[hit]]
        in_comm[comm == UNKNOWN_COMMUNITY] = 0.0
        totals = np.where(u_ok, self._totals[gu0] if len(self._totals) else 0.0, 0.0)
        alpha = cfg.community_alpha
        community = -np.log((in_comm + alpha) / (totals + alpha * self._k))
        return new, rarity + community + novelty

    def update(self, codes: BatchCodes, new_keys: np.ndarray, first: np.ndarray) -> list[int]:
        """Score today's new edges; aggregate the batch. Returns users with new hops."""
        u, s, d, ts = codes.user, codes.src, codes.dst, codes.ts
        triple = (u << 2 * HOST_BITS) | (s << HOST_BITS) | d
        self._edge_parts.append(
            np.column_stack([triple, np.ones(len(u), dtype=np.int64), codes.failed, ts, ts])
        )
        self._rows += len(u)
        if len(self._edge_parts) >= 64:
            self._compact()
        if not len(new_keys):
            return []
        fu, fd = new_keys >> HOST_BITS, new_keys & _FB_MASK
        new, surprise = self.surprise(fu, fd)
        self.scored.extend(
            zip(fu[new].tolist(), fd[new].tolist(), surprise[new].tolist(), strict=True)
        )
        hot = new & (surprise >= self.threshold)
        if not hot.any():
            return []
        names = self.features.hosts.names()
        touched = []
        for i in np.flatnonzero(hot):
            j = first[i]
            hop = Hop(
                int(fu[i]), str(names[s[j]]), str(names[fd[i]]), int(ts[j]), float(surprise[i])
            )
            self.hops.setdefault(hop.user, []).append(hop)
            touched.append(hop.user)
        return touched

    def _compact(self) -> None:
        part = np.concatenate(self._edge_parts)
        order = np.argsort(part[:, 0], kind="stable")
        part = part[order]
        starts = np.r_[0, np.flatnonzero(np.diff(part[:, 0])) + 1]
        merged = np.column_stack(
            [
                part[starts, 0],
                np.add.reduceat(part[:, 1], starts),
                np.add.reduceat(part[:, 2], starts),
                np.minimum.reduceat(part[:, 3], starts),
                np.maximum.reduceat(part[:, 4], starts),
            ]
        )
        self._edge_parts = [merged]

    def edges(self) -> pd.DataFrame:
        """The day's (user, src, dst) edges, as :func:`daily_edges` returns them."""
        if not self._edge_parts:
            return pd.DataFrame(columns=EDGE_COLUMNS)
        self._compact()
        part = self._edge_parts[0]
        users = self.features.users.names()
        hosts = self.features.hosts.names()
        key = part[:, 0]
        frame = pd.DataFrame(
            {
                "day": self.day,
                "user": users[key >> 2 * HOST_BITS].astype(str),
                "src": hosts[(key >> HOST_BITS) & _FB_MASK].astype(str),
                "dst": hosts[key & _FB_MASK].astype(str),
                "events": part[:, 1].astype("int64"),
                "failed": part[:, 2].astype("int64"),
                "first_ts": part[:, 3].astype("int64"),
                "last_ts": part[:, 4].astype("int64"),
            }
        )
        out: pd.DataFrame = frame[EDGE_COLUMNS].sort_values(
            ["user", "src", "dst"], ignore_index=True
        )
        return out

    def close(self) -> GraphDay | None:
        """Run the batch graph step on the day's edges (updates the history)."""
        edges = self.edges()
        if edges.empty:
            return None
        return self.graph.add_day(self.day, edges)
