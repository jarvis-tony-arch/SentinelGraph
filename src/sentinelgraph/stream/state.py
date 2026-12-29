"""Rolling per-user state: the Phase 4 user-day features, updated per message.

The batch builder computes a user-day's features once the day is over. The
streaming scorer needs them at any moment of the day, for the users it just
saw. :class:`IntradayFeatures` keeps, for the current day, exactly what the
batch formulas need (per-user counters, sets of keys seen today, key counts),
and reads the history from the shared :class:`FeatureBuilder` of earlier days,
which does not change until the day closes.

At the end of a day the values equal the batch rows bit for bit (a test and the
Phase 10 consistency check compare them): the same formulas over the same
events. During the day, destination entropy is kept incrementally as
``log2 T - sum(c log2 c) / T``, which equals the batch value up to rounding;
the end-of-day rows recompute it exactly as batch does, because a difference
of one rounding step can move a value across a step of the detector's ECDF.

History moves on only through ``FeatureBuilder.finish_day``, as in batch, so
features at time t use the events of the day so far and earlier days only.
"""

from itertools import repeat

import numpy as np
import pandas as pd

from sentinelgraph.config.settings import FeaturesConfig
from sentinelgraph.features.daily import (
    FEATURE_COLUMNS,
    HOST_BITS,
    INT_COLUMNS,
    Z_FEATURES,
    BatchCodes,
    FeatureBuilder,
)
from sentinelgraph.ingest.chunked import SECONDS_PER_DAY

_HOST_MASK = (1 << HOST_BITS) - 1
_COUNTERS = ("total", "success", "failed", "cross_user", "ntlm", "kerberos")
_PER_USER = (
    "unique_dst",
    "unique_src",
    "unique_auth",
    "unique_logon",
    "first_dst",
    "first_auth",
    "first_triples",
    "rare_dst",
    "busiest",
    "active_buckets",
    "burst",
)


def _grow(array: np.ndarray, size: int, fill: float = 0) -> np.ndarray:
    if len(array) >= size:
        return array
    pad = np.full((size - len(array), *array.shape[1:]), fill, dtype=array.dtype)
    return np.concatenate([array, pad])


def _ratio(num: np.ndarray, den: np.ndarray, default: float = 0.0) -> np.ndarray:
    num = np.asarray(num, dtype=float)
    den = np.asarray(den, dtype=float)
    out: np.ndarray = np.divide(num, den, out=np.full(len(num), default), where=den > 0)
    return out


def _clog(c: np.ndarray) -> np.ndarray:
    """c * log2(c), with 0 for c = 0."""
    c = np.asarray(c, dtype=float)
    out = np.zeros(len(c))
    pos = c > 0
    out[pos] = c[pos] * np.log2(c[pos])
    return out


def _unique_counts(keys: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    uk, counts = np.unique(keys, return_counts=True)
    return uk, counts.astype(np.int64)


def _in_sorted(keys: np.ndarray, sorted_keys: np.ndarray) -> np.ndarray:
    if not len(sorted_keys) or not len(keys):
        return np.zeros(len(keys), dtype=bool)
    idx = np.searchsorted(sorted_keys, keys)
    idx[idx == len(sorted_keys)] = 0
    found: np.ndarray = sorted_keys[idx] == keys
    return found


class _CountMap:
    """int64 key -> count, updated with batches of unique keys."""

    def __init__(self) -> None:
        self.counts: dict[int, int] = {}

    def add(self, keys: np.ndarray, counts: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Add ``counts`` to ``keys`` (unique); return the old and new counts."""
        get = self.counts.get
        klist = keys.tolist()
        old = np.fromiter(map(get, klist, repeat(0)), dtype=np.int64, count=len(klist))
        new = old + counts
        self.counts.update(zip(klist, new.tolist(), strict=True))
        return old, new


class _KeySet:
    """A set of int64 keys; ``add`` returns which of the (unique) keys were new."""

    def __init__(self) -> None:
        self.keys: set[int] = set()

    def add(self, keys: np.ndarray) -> np.ndarray:
        seen = self.keys
        klist = keys.tolist()
        fresh = np.fromiter((k not in seen for k in klist), dtype=bool, count=len(klist))
        seen.update(k for k, f in zip(klist, fresh.tolist(), strict=True) if f)
        return fresh


class IntradayFeatures:
    """Features of every user active so far today, kept current message by message."""

    def __init__(self, builder: FeatureBuilder, day: int) -> None:
        self.builder = builder
        self.cfg: FeaturesConfig = builder.cfg
        self.day = day
        h = builder.history
        self._n = 0
        self.counters = {name: np.zeros(0, dtype=np.int64) for name in _COUNTERS}
        self.first_ts = np.zeros(0, dtype=np.int64)
        self.last_ts = np.zeros(0, dtype=np.int64)
        self.hours = np.zeros((0, 24), dtype=np.int64)
        self.clogc = np.zeros(0)
        self.unique_dst: np.ndarray = np.zeros(0, dtype=np.int64)
        self.unique_src: np.ndarray = np.zeros(0, dtype=np.int64)
        self.unique_auth: np.ndarray = np.zeros(0, dtype=np.int64)
        self.unique_logon: np.ndarray = np.zeros(0, dtype=np.int64)
        self.first_dst: np.ndarray = np.zeros(0, dtype=np.int64)
        self.first_auth: np.ndarray = np.zeros(0, dtype=np.int64)
        self.first_triples: np.ndarray = np.zeros(0, dtype=np.int64)
        self.rare_dst: np.ndarray = np.zeros(0, dtype=np.int64)
        self.busiest: np.ndarray = np.zeros(0, dtype=np.int64)
        self.active_buckets: np.ndarray = np.zeros(0, dtype=np.int64)
        self.burst: np.ndarray = np.zeros(0, dtype=np.int64)
        self.dst_counts = _CountMap()
        self.bucket_counts = _CountMap()
        self.fail_counts = _CountMap()
        self.src_keys = _KeySet()
        self.auth_keys = _KeySet()
        self.logon_keys = _KeySet()
        self.triple_keys = _KeySet()
        # History, fixed for the day.
        self._hist_dst = h.dst_pairs.keys
        self._hist_auth = h.auth_pairs.keys
        self._hist_triples = h.triples.keys
        self._host_users = h.host_users
        self._user_hours = h.user_hours
        self._day_type = h.day_type
        self._welford = {z: h.welford.get(z, np.zeros((0, 3))) for z in Z_FEATURES}
        self._night: np.ndarray | None = None
        if self.cfg.night_hours and h.global_hours.sum() > 0:
            night = np.zeros(24, dtype=bool)
            night[np.argsort(h.global_hours, kind="stable")[: self.cfg.night_hours]] = True
            self._night = night
        self._weekend = (day % 7) in self.cfg.weekend_days
        self._top_host = self._history_top_host()

    # ------------------------------------------------------------------ update
    def _history_top_host(self) -> np.ndarray:
        """Each user's most-used destination in the history (the batch peer group)."""
        h = self.builder.history
        n = len(self.builder.users)
        top = np.full(n, -1, dtype=np.int64)
        if len(h.pair_keys):
            names = self.builder.hosts.names().astype(str)
            name_rank = np.argsort(np.argsort(names, kind="stable"))
            pu = h.pair_keys >> HOST_BITS
            order = np.lexsort((name_rank[h.pair_keys & _HOST_MASK], -h.pair_counts, pu))
            first = np.r_[True, np.diff(pu[order]) != 0]
            top[pu[order][first]] = h.pair_keys[order][first] & _HOST_MASK
        return top

    def _resize(self, n: int) -> None:
        if n <= self._n:
            return
        for name in _COUNTERS:
            self.counters[name] = _grow(self.counters[name], n)
        self.first_ts = _grow(self.first_ts, n, np.iinfo(np.int64).max)
        self.last_ts = _grow(self.last_ts, n, np.iinfo(np.int64).min)
        self.hours = _grow(self.hours, n)
        self.clogc = _grow(self.clogc, n)
        for name in _PER_USER:
            setattr(self, name, _grow(getattr(self, name), n))
        self._top_host = _grow(self._top_host, n, -1)
        self._n = n

    def update(self, codes: BatchCodes) -> tuple[np.ndarray, np.ndarray]:
        """Fold one batch in.

        Returns the (user, destination) keys first seen today and, for each, the
        index of its first event in the batch.
        """
        self._resize(len(self.builder.users))
        u, s, d = codes.user, codes.src, codes.dst
        n = self._n
        for name, flag in (
            ("total", None),
            ("success", codes.success),
            ("failed", codes.failed),
            ("cross_user", codes.cross_user),
            ("ntlm", codes.ntlm),
            ("kerberos", codes.kerberos),
        ):
            users = u if flag is None else u[flag]
            self.counters[name] += np.bincount(users, minlength=n)
        np.minimum.at(self.first_ts, u, codes.ts)
        np.maximum.at(self.last_ts, u, codes.ts)
        hour = (codes.ts % SECONDS_PER_DAY) // 3600
        np.add.at(self.hours, (u, hour), 1)

        # Destinations: distinct count, entropy terms, first-seen and rare hosts.
        keys, first, counts = np.unique((u << HOST_BITS) | d, return_index=True, return_counts=True)
        old, new = self.dst_counts.add(keys, counts.astype(np.int64))
        ku = keys >> HOST_BITS
        np.add.at(self.clogc, ku, _clog(new) - _clog(old))
        fresh = old == 0
        new_keys = keys[fresh]
        nu = ku[fresh]
        np.add.at(self.unique_dst, nu, 1)
        np.add.at(self.first_dst, nu[~_in_sorted(new_keys, self._hist_dst)], 1)
        host_users = _grow(self._host_users, len(self.builder.hosts))
        rare = host_users[new_keys & _HOST_MASK] <= self.cfg.rare_host_max_users
        np.add.at(self.rare_dst, nu[rare], 1)
        first_new = first[fresh]

        for keyset, shift, values, target in (
            (self.src_keys, HOST_BITS, s, "unique_src"),
            (self.logon_keys, 8, codes.logon, "unique_logon"),
        ):
            k = np.unique((u << shift) | values)
            np.add.at(getattr(self, target), k[keyset.add(k)] >> shift, 1)
        k = np.unique((u << 8) | codes.auth)
        k = k[self.auth_keys.add(k)]
        np.add.at(self.unique_auth, k >> 8, 1)
        np.add.at(self.first_auth, k[~_in_sorted(k, self._hist_auth)] >> 8, 1)
        k = np.unique((u << 2 * HOST_BITS) | (s << HOST_BITS) | d)
        k = k[self.triple_keys.add(k)]
        np.add.at(self.first_triples, k[~_in_sorted(k, self._hist_triples)] >> 2 * HOST_BITS, 1)

        # Time buckets: the busiest one, how many are active, the worst failure burst.
        bucket = (codes.ts - self.day * SECONDS_PER_DAY) // self.cfg.bucket_seconds
        bkeys = (u << 8) | bucket
        keys, counts = _unique_counts(bkeys)
        old, new = self.bucket_counts.add(keys, counts)
        np.maximum.at(self.busiest, keys >> 8, new)
        np.add.at(self.active_buckets, keys[old == 0] >> 8, 1)
        if codes.failed.any():
            keys, counts = _unique_counts(bkeys[codes.failed])
            _, new = self.fail_counts.add(keys, counts)
            np.maximum.at(self.burst, keys >> 8, new)
        return new_keys, first_new

    # ---------------------------------------------------------------- features
    @property
    def active(self) -> np.ndarray:
        """Codes of the users with at least one event today."""
        return np.flatnonzero(self.counters["total"] > 0)

    def features(self, users: np.ndarray | None = None) -> pd.DataFrame:
        """Feature rows (``day``, ``user`` and the 26 features) for ``users`` (codes).

        Default: every user active today, sorted by name as in the batch table.
        """
        sort = users is None
        users = self.active if users is None else np.asarray(users, dtype=np.int64)
        c = {name: arr[users].astype(float) for name, arr in self.counters.items()}
        total = c["total"]
        out: dict[str, np.ndarray] = {
            "total_events": total,
            "success_events": c["success"],
            "failed_events": c["failed"],
            "failure_rate": _ratio(c["failed"] * 100, total),
            "cross_user_events": c["cross_user"],
            "failure_burst_max": self.burst[users].astype(float),
        }
        out["unique_destination_computers"] = self.unique_dst[users].astype(float)
        out["unique_source_computers"] = self.unique_src[users].astype(float)
        out["unique_authentication_types"] = self.unique_auth[users].astype(float)
        out["unique_logon_types"] = self.unique_logon[users].astype(float)
        if sort:
            out["destination_entropy"] = self._exact_entropy()[users]
        else:
            log_total = np.log2(np.where(total > 0, total, 1.0))
            out["destination_entropy"] = np.where(
                total > 0, log_total - _ratio(self.clogc[users], total), 0.0
            )
        out["ntlm_share"] = _ratio(c["ntlm"], c["ntlm"] + c["kerberos"])
        span = (self.last_ts[users] - self.first_ts[users]).astype(float)
        out["active_time_span"] = np.where(total > 0, span, 0.0)
        out["active_buckets"] = self.active_buckets[users].astype(float)
        out["burstiness"] = _ratio(self.busiest[users] * out["active_buckets"], total)
        hours = self.hours[users].astype(float)
        hist = _grow(self._user_hours, self._n)[users]
        seen = hist.sum(axis=1)
        share = np.divide(hist, seen[:, None], out=np.ones_like(hist), where=seen[:, None] > 0)
        unusual = (seen[:, None] > 0) & (share < self.cfg.off_hours_min_share)
        out["off_hours_share"] = _ratio((hours * unusual).sum(axis=1), total)
        if self._night is not None:
            out["night_share"] = _ratio(hours[:, self._night].sum(axis=1), total)
        else:
            out["night_share"] = np.zeros(len(users))
        day_type = _grow(self._day_type, self._n)[users]
        col = 2 if self._weekend else 0
        usual = _ratio(day_type[:, col], day_type[:, col + 1])
        out["day_type_volume_ratio"] = _ratio(total, usual, default=1.0)
        out["first_seen_destinations"] = self.first_dst[users].astype(float)
        out["first_seen_auth_types"] = self.first_auth[users].astype(float)
        out["first_seen_src_dst_pairs"] = self.first_triples[users].astype(float)
        out["rare_destinations"] = self.rare_dst[users].astype(float)
        for z_name, base in Z_FEATURES.items():
            state = _grow(self._welford[z_name], self._n)[users]
            count, mean, m2 = state[:, 0], state[:, 1], state[:, 2]
            std = np.maximum(np.sqrt(_ratio(m2, count - 1)), self.cfg.z_std_floor)
            out[z_name] = np.where(count >= 2, (out[base] - mean) / std, 0.0)
        out["peer_destination_deviation"] = self._peer_deviation(users)

        frame = pd.DataFrame({"day": self.day, "user": self.builder.users.names()[users]})
        for name in FEATURE_COLUMNS:
            frame[name] = out[name].astype("int64" if name in INT_COLUMNS else "float64")
        frame["user"] = frame["user"].astype(str)
        if sort:
            frame = frame.sort_values("user", ignore_index=True)
        return frame

    def _exact_entropy(self) -> np.ndarray:
        """Entropy of every user's destinations, with the batch builder's arithmetic."""
        counts = self.dst_counts.counts
        keys = np.fromiter(counts.keys(), dtype=np.int64, count=len(counts))
        values = np.fromiter(counts.values(), dtype=np.int64, count=len(counts))
        order = np.argsort(keys, kind="stable")
        keys, values = keys[order], values[order]
        users = keys >> HOST_BITS
        p = values / self.counters["total"].astype(float)[users]
        out: np.ndarray = np.bincount(users, weights=-p * np.log2(p), minlength=self._n)
        return out[: self._n].astype(float)

    def _peer_deviation(self, users: np.ndarray) -> np.ndarray:
        """Robust z of distinct destinations within today's peer group (same top host)."""
        active = self.active
        peers = pd.DataFrame(
            {"peer": self._top_host[active], "x": self.unique_dst[active].astype(float)}
        )
        median = peers.groupby("peer")["x"].transform("median")
        mad = (peers["x"] - median).abs().groupby(peers["peer"]).transform("median")
        deviation = np.zeros(self._n)
        deviation[active] = ((peers["x"] - median) / (1.4826 * mad + 1)).to_numpy()
        out: np.ndarray = deviation[users]
        return out
