"""Per user-day features, built by streaming the day-partitioned Parquet.

One row per (user, day). The unit of detection is the user-day: an analyst
reviews the accounts flagged for a day once that day's logs are in.

No look-ahead: a row for day ``d`` uses that day's events plus history from
days strictly before ``d``. Days are processed in time order and every piece
of history is updated only after the day's rows are computed, so a later day
can never change an earlier row (a test checks this by rebuilding with fewer
days). On the first built day there is no history: novelty counts equal the
distinct counts, and history-based features fall back to neutral values.

Feature families (security rationale in brackets; see FEATURE_FAMILIES):

* volume: events, successes, failures, failure rate, cross-user logons, and
  the most failures in one time bucket [password guessing comes in bursts;
  credential theft shows as logging on as another account].
* temporal: share of events in hours the user rarely used before; share in
  night hours (the quietest hours of all earlier days); today's volume
  against the user's usual weekday or weekend volume; burstiness (busiest
  bucket against the average active bucket); active buckets; active span
  [attackers work when the account owner does not, and in bursts].
* novelty: destinations, authentication types and (source, destination)
  pairs this user never used before; destinations at most a few users ever
  used before [lateral movement reaches hosts the account never needed].
* diversity: distinct destinations, sources, authentication and logon types;
  entropy of destinations; NTLM share of NTLM + Kerberos logons [scanning
  touches many hosts evenly; pass-the-hash relies on NTLM].
* peer: z-scores of events, destinations and failures against the user's own
  earlier days; deviation of destinations from peers who share the user's
  usual host [a change for this user, or unusual for this kind of user].
"""

import json
import time
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow.dataset as ds

from sentinelgraph import __version__
from sentinelgraph.config.settings import STATUS_FAIL, STATUS_SUCCESS, FeaturesConfig
from sentinelgraph.ingest.accounts import POLICIES
from sentinelgraph.ingest.chunked import SECONDS_PER_DAY
from sentinelgraph.ingest.dataset import available_days, iter_auth_batches
from sentinelgraph.utils.logging_utils import fields, get_logger
from sentinelgraph.utils.run_info import PeakMemory, git_commit

logger = get_logger(__name__)

USER_DAY_FILE = "user_day.parquet"
FEATURES_MANIFEST = "manifest_features.json"
# Bump when feature definitions change, so stored tables are rebuilt.
FEATURE_VERSION = 2

FEATURE_FAMILIES: dict[str, list[str]] = {
    "volume": [
        "total_events",
        "success_events",
        "failed_events",
        "failure_rate",
        "cross_user_events",
        "failure_burst_max",
    ],
    "temporal": [
        "active_time_span",
        "off_hours_share",
        "night_share",
        "day_type_volume_ratio",
        "burstiness",
        "active_buckets",
    ],
    "novelty": [
        "first_seen_destinations",
        "first_seen_auth_types",
        "first_seen_src_dst_pairs",
        "rare_destinations",
    ],
    "diversity": [
        "unique_destination_computers",
        "unique_source_computers",
        "unique_authentication_types",
        "unique_logon_types",
        "destination_entropy",
        "ntlm_share",
    ],
    "peer": [
        "z_total_events",
        "z_unique_destinations",
        "z_failed_events",
        "peer_destination_deviation",
    ],
}
FEATURE_COLUMNS = [c for cols in FEATURE_FAMILIES.values() for c in cols]
_INT_COLUMNS = {
    "total_events",
    "success_events",
    "failed_events",
    "cross_user_events",
    "failure_burst_max",
    "active_time_span",
    "active_buckets",
    "first_seen_destinations",
    "first_seen_auth_types",
    "first_seen_src_dst_pairs",
    "rare_destinations",
    "unique_destination_computers",
    "unique_source_computers",
    "unique_authentication_types",
    "unique_logon_types",
}
_Z_FEATURES = {
    "z_total_events": "total_events",
    "z_unique_destinations": "unique_destination_computers",
    "z_failed_events": "failed_events",
}
_READ_COLUMNS = [
    "timestamp",
    "source_user",
    "destination_user",
    "source_computer",
    "destination_computer",
    "authentication_type",
    "logon_type",
    "status",
]
_HOST_BITS = 16  # host codes must fit in 16 bits for (user, src, dst) keys
_HOST_MASK = (1 << _HOST_BITS) - 1


class Encoder:
    """Map strings to stable integer codes, growing as new values appear."""

    def __init__(self, limit: int, what: str) -> None:
        self.codes: dict[str, int] = {}
        self._limit = limit
        self._what = what

    def __len__(self) -> int:
        return len(self.codes)

    def encode(self, values: pd.Series) -> np.ndarray:
        codes = self.codes
        for value in values.unique():
            if value not in codes:
                codes[value] = len(codes)
        if len(codes) > self._limit:
            raise ValueError(f"More than {self._limit} distinct {self._what}")
        return values.map(codes).to_numpy(dtype=np.int64)

    def names(self) -> np.ndarray:
        out = np.empty(len(self.codes), dtype=object)
        for name, code in self.codes.items():
            out[code] = name
        return out


def _sum_by_key(keys: np.ndarray, values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Unique keys and the sum of ``values`` for each."""
    if not len(keys):
        return keys.astype(np.int64), values.astype(np.int64)
    order = np.argsort(keys, kind="stable")
    keys, values = keys[order], values[order]
    starts = np.r_[0, np.flatnonzero(np.diff(keys)) + 1]
    return keys[starts], np.add.reduceat(values, starts)


def _grow(array: np.ndarray, size: int) -> np.ndarray:
    """Pad the first axis with zeros up to ``size``."""
    if len(array) >= size:
        return array
    pad = np.zeros((size - len(array), *array.shape[1:]), dtype=array.dtype)
    return np.concatenate([array, pad])


def _ratio(num: np.ndarray, den: np.ndarray, default: float = 0.0) -> np.ndarray:
    num = np.asarray(num, dtype=float)
    out: np.ndarray = np.divide(num, den, out=np.full(len(num), default), where=den > 0)
    return out


@dataclass
class _KeySet:
    """A growing set of int64 keys seen on earlier days."""

    keys: np.ndarray = field(default_factory=lambda: np.empty(0, dtype=np.int64))

    def new_mask(self, keys: np.ndarray) -> np.ndarray:
        return ~np.isin(keys, self.keys)

    def add(self, keys: np.ndarray) -> None:
        self.keys = np.union1d(self.keys, keys)


@dataclass
class _History:
    """Everything carried over from earlier days."""

    dst_pairs: _KeySet = field(default_factory=_KeySet)
    auth_pairs: _KeySet = field(default_factory=_KeySet)
    triples: _KeySet = field(default_factory=_KeySet)
    host_users: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.int64))
    pair_keys: np.ndarray = field(default_factory=lambda: np.empty(0, dtype=np.int64))
    pair_counts: np.ndarray = field(default_factory=lambda: np.empty(0, dtype=np.int64))
    user_hours: np.ndarray = field(default_factory=lambda: np.zeros((0, 24)))
    global_hours: np.ndarray = field(default_factory=lambda: np.zeros(24))
    # Per user: weekday events, weekday days, weekend events, weekend days.
    day_type: np.ndarray = field(default_factory=lambda: np.zeros((0, 4)))
    # Per user and z-feature: Welford count, mean and M2.
    welford: dict[str, np.ndarray] = field(default_factory=dict)


@dataclass
class _Day:
    """Batch partials for one day."""

    sums: dict[str, np.ndarray] = field(default_factory=dict)
    first_ts: dict[int, int] = field(default_factory=dict)
    last_ts: dict[int, int] = field(default_factory=dict)
    parts: dict[str, list[tuple[np.ndarray, np.ndarray]]] = field(default_factory=dict)
    events: int = 0

    def add(self, name: str, keys: np.ndarray, counts: np.ndarray | None = None) -> None:
        if counts is None:
            keys = np.unique(keys)
            counts = np.ones(len(keys), dtype=np.int64)
        else:
            keys, counts = _sum_by_key(keys, counts)
        self.parts.setdefault(name, []).append((keys, counts))

    def combined(self, name: str, distinct: bool = False) -> tuple[np.ndarray, np.ndarray]:
        parts = self.parts.get(name, [])
        if not parts:
            return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.int64)
        keys = np.concatenate([k for k, _ in parts])
        counts = np.concatenate([c for _, c in parts])
        keys, counts = _sum_by_key(keys, counts)
        return (keys, np.ones(len(keys), dtype=np.int64)) if distinct else (keys, counts)


@dataclass
class _Context:
    """Arrays shared by the feature families for one day."""

    day: int
    n: int
    sums: dict[str, np.ndarray]
    total: np.ndarray
    active: np.ndarray
    dst_keys: np.ndarray
    dst_counts: np.ndarray
    dst_user: np.ndarray
    dst_host: np.ndarray
    auth_keys: np.ndarray
    triple_keys: np.ndarray
    hour_user: np.ndarray
    hour: np.ndarray
    hour_counts: np.ndarray
    new_dst: np.ndarray = field(default_factory=lambda: np.empty(0, dtype=bool))


@dataclass
class BatchCodes:
    """One batch's events as integer codes (see :class:`FeatureBuilder`)."""

    user: np.ndarray
    src: np.ndarray
    dst: np.ndarray
    auth: np.ndarray
    logon: np.ndarray
    ts: np.ndarray
    failed: np.ndarray
    success: np.ndarray
    cross_user: np.ndarray
    ntlm: np.ndarray
    kerberos: np.ndarray


class _Builder:
    """Streams days in order and turns each into feature rows."""

    def __init__(self, cfg: FeaturesConfig) -> None:
        self.cfg = cfg
        self.users = Encoder(2**31, "users")
        self.hosts = Encoder(2**_HOST_BITS, "computers")
        self.auths = Encoder(255, "authentication types")
        self.logons = Encoder(255, "logon types")
        self.history = _History()

    def add_batch(self, day: int, batch: pd.DataFrame, acc: _Day) -> BatchCodes:
        u = self.users.encode(batch["source_user"])
        s = self.hosts.encode(batch["source_computer"])
        d = self.hosts.encode(batch["destination_computer"])
        a = self.auths.encode(batch["authentication_type"])
        lt = self.logons.encode(batch["logon_type"])
        ts = batch["timestamp"].to_numpy(dtype=np.int64)
        failed = batch["status"].eq(STATUS_FAIL).to_numpy()
        auth = batch["authentication_type"]
        n = len(self.users)
        flags = {
            "total_events": np.ones(len(u), dtype=bool),
            "success_events": batch["status"].eq(STATUS_SUCCESS).to_numpy(),
            "failed_events": failed,
            "cross_user_events": batch["source_user"].ne(batch["destination_user"]).to_numpy(),
            "ntlm_events": auth.eq("NTLM").to_numpy(),
            "kerberos_events": auth.eq("Kerberos").to_numpy(),
        }
        for name, flag in flags.items():
            counts = np.bincount(u, weights=flag.astype(float), minlength=n)
            acc.sums[name] = _grow(acc.sums.get(name, np.zeros(0)), n) + counts
        times = pd.Series(ts).groupby(u).agg(["min", "max"])
        for code, lo, hi in zip(times.index, times["min"], times["max"], strict=True):
            acc.first_ts[code] = min(acc.first_ts.get(code, lo), lo)
            acc.last_ts[code] = max(acc.last_ts.get(code, hi), hi)
        acc.events += len(u)

        ones = np.ones(len(u), dtype=np.int64)
        bucket = (ts - day * SECONDS_PER_DAY) // self.cfg.bucket_seconds
        hour = (ts % SECONDS_PER_DAY) // 3600
        acc.add("user_dst", (u << _HOST_BITS) | d, ones)
        acc.add("user_src", (u << _HOST_BITS) | s)
        acc.add("user_auth", (u << 8) | a)
        acc.add("user_logon", (u << 8) | lt)
        acc.add("triples", (u << 2 * _HOST_BITS) | (s << _HOST_BITS) | d)
        acc.add("buckets", (u << 8) | bucket, ones)
        acc.add("fail_buckets", ((u << 8) | bucket)[failed], ones[failed])
        acc.add("hours", u * 24 + hour, ones)
        return BatchCodes(
            user=u,
            src=s,
            dst=d,
            auth=a,
            logon=lt,
            ts=ts,
            failed=failed,
            success=flags["success_events"],
            cross_user=flags["cross_user_events"],
            ntlm=flags["ntlm_events"],
            kerberos=flags["kerberos_events"],
        )

    def finish_day(self, day: int, acc: _Day) -> pd.DataFrame:
        n = len(self.users)
        sums = {k: _grow(v, n) for k, v in acc.sums.items()}
        dst_keys, dst_counts = acc.combined("user_dst")
        hour_keys, hour_counts = acc.combined("hours")
        ctx = _Context(
            day=day,
            n=n,
            sums=sums,
            total=sums["total_events"],
            active=np.flatnonzero(sums["total_events"] > 0),
            dst_keys=dst_keys,
            dst_counts=dst_counts,
            dst_user=dst_keys >> _HOST_BITS,
            dst_host=dst_keys & _HOST_MASK,
            auth_keys=acc.combined("user_auth", True)[0],
            triple_keys=acc.combined("triples", True)[0],
            hour_user=hour_keys // 24,
            hour=hour_keys % 24,
            hour_counts=hour_counts,
        )
        out: dict[str, np.ndarray] = {}
        out.update(self._volume(ctx, acc))
        out.update(self._diversity(ctx, acc))
        out.update(self._temporal(ctx, acc))
        out.update(self._novelty(ctx))
        out.update(self._peer(ctx, out))
        frame = pd.DataFrame({"day": day, "user": self.users.names()[ctx.active]})
        for name in FEATURE_COLUMNS:
            values = out[name][ctx.active]
            frame[name] = values.astype("int64" if name in _INT_COLUMNS else "float64")
        self._update_history(ctx, out)
        return frame.sort_values("user", ignore_index=True)

    def _per_user(
        self, ctx: _Context, users: np.ndarray, weights: np.ndarray | None = None
    ) -> np.ndarray:
        counts: np.ndarray = np.bincount(users, weights=weights, minlength=ctx.n)[: ctx.n]
        return counts.astype(float)

    def _volume(self, ctx: _Context, acc: _Day) -> dict[str, np.ndarray]:
        """Volume and outcome. Rationale: password guessing shows as bursts of failures,
        and stolen credentials show as logons on behalf of other accounts."""
        out = {
            name: ctx.sums[name]
            for name in ("total_events", "success_events", "failed_events", "cross_user_events")
        }
        out["failure_rate"] = _ratio(out["failed_events"] * 100, ctx.total)
        f_keys, f_counts = acc.combined("fail_buckets")
        burst = np.zeros(ctx.n)
        np.maximum.at(burst, f_keys >> 8, f_counts)
        out["failure_burst_max"] = burst
        return out

    def _diversity(self, ctx: _Context, acc: _Day) -> dict[str, np.ndarray]:
        """Diversity. Rationale: scanning and lateral movement spread logons evenly over many
        hosts, and pass-the-hash forces NTLM where the account normally uses Kerberos."""
        per_user = self._per_user
        p = ctx.dst_counts / ctx.total[ctx.dst_user]
        ntlm, kerberos = ctx.sums["ntlm_events"], ctx.sums["kerberos_events"]
        return {
            "unique_destination_computers": per_user(ctx, ctx.dst_user),
            "unique_source_computers": per_user(
                ctx, acc.combined("user_src", True)[0] >> _HOST_BITS
            ),
            "unique_authentication_types": per_user(ctx, ctx.auth_keys >> 8),
            "unique_logon_types": per_user(ctx, acc.combined("user_logon", True)[0] >> 8),
            "destination_entropy": per_user(ctx, ctx.dst_user, -p * np.log2(p)),
            # NTLM / (NTLM + Kerberos): the NTLM-to-Kerberos ratio, bounded to [0, 1].
            "ntlm_share": _ratio(ntlm, ntlm + kerberos),
        }

    def _temporal(self, ctx: _Context, acc: _Day) -> dict[str, np.ndarray]:
        """Temporal. Rationale: an intruder works when the account owner does not (outside
        the user's own usual hours, at night) and in bursts rather than a workday rhythm."""
        h, cfg, n = self.history, self.cfg, ctx.n
        out: dict[str, np.ndarray] = {}
        span = np.zeros(n)
        for code, lo in acc.first_ts.items():
            span[code] = acc.last_ts[code] - lo
        out["active_time_span"] = span
        b_keys, b_counts = acc.combined("buckets")
        busiest = np.zeros(n)
        np.maximum.at(busiest, b_keys >> 8, b_counts)
        out["active_buckets"] = self._per_user(ctx, b_keys >> 8)
        out["burstiness"] = _ratio(busiest * out["active_buckets"], ctx.total)
        # Per-user baseline: the share of this user's earlier events in each hour.
        hu, hh, counts = ctx.hour_user, ctx.hour, ctx.hour_counts
        user_hours = _grow(h.user_hours, n)
        seen = user_hours.sum(axis=1)[hu]
        usual_share = _ratio(user_hours[hu, hh], seen, default=1.0)
        unusual = (seen > 0) & (usual_share < cfg.off_hours_min_share)
        out["off_hours_share"] = _ratio(
            self._per_user(ctx, hu[unusual], counts[unusual]), ctx.total
        )
        # Night: the quietest hours over everyone's earlier days (LANL gives no clock time).
        if cfg.night_hours and h.global_hours.sum() > 0:
            night = np.zeros(24, dtype=bool)
            night[np.argsort(h.global_hours, kind="stable")[: cfg.night_hours]] = True
            in_night = night[hh]
            out["night_share"] = _ratio(
                self._per_user(ctx, hu[in_night], counts[in_night]), ctx.total
            )
        else:
            out["night_share"] = np.zeros(n)
        # Today's volume against this user's usual volume on the same kind of day.
        day_type = _grow(h.day_type, n)
        col = 2 if (ctx.day % 7) in cfg.weekend_days else 0
        usual_volume = _ratio(day_type[:, col], day_type[:, col + 1])
        out["day_type_volume_ratio"] = _ratio(ctx.total, usual_volume, default=1.0)
        return out

    def _novelty(self, ctx: _Context) -> dict[str, np.ndarray]:
        """Novelty. Rationale: lateral movement reaches hosts, paths and protocols the
        account never needed before, often hosts almost nobody else uses."""
        h, per_user = self.history, self._per_user
        new_dst = h.dst_pairs.new_mask(ctx.dst_keys)
        new_auth = h.auth_pairs.new_mask(ctx.auth_keys)
        new_triples = h.triples.new_mask(ctx.triple_keys)
        host_users = _grow(h.host_users, len(self.hosts))
        rare = host_users[ctx.dst_host] <= self.cfg.rare_host_max_users
        ctx.new_dst = new_dst
        return {
            "first_seen_destinations": per_user(ctx, ctx.dst_user[new_dst]),
            "first_seen_auth_types": per_user(ctx, ctx.auth_keys[new_auth] >> 8),
            "first_seen_src_dst_pairs": per_user(
                ctx, ctx.triple_keys[new_triples] >> 2 * _HOST_BITS
            ),
            "rare_destinations": per_user(ctx, ctx.dst_user[rare]),
        }

    def _peer(self, ctx: _Context, out: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
        """Peer-relative. Rationale: a compromised account behaves unlike its own past and
        unlike accounts with the same role (here: the same most-used host)."""
        h, n = self.history, ctx.n
        result: dict[str, np.ndarray] = {}
        for z_name, base in _Z_FEATURES.items():
            state = _grow(h.welford.get(z_name, np.zeros((0, 3))), n)
            count, mean, m2 = state[:, 0], state[:, 1], state[:, 2]
            std = np.maximum(np.sqrt(_ratio(m2, count - 1)), self.cfg.z_std_floor)
            result[z_name] = np.where(count >= 2, (out[base] - mean) / std, 0.0)
            h.welford[z_name] = state
        # Peers share the most-used destination so far; ties go to the first host name.
        top_host = np.full(n, -1, dtype=np.int64)
        if len(h.pair_keys):
            pu = h.pair_keys >> _HOST_BITS
            name_rank = np.argsort(np.argsort(self.hosts.names().astype(str), kind="stable"))
            order = np.lexsort((name_rank[h.pair_keys & _HOST_MASK], -h.pair_counts, pu))
            first = np.r_[True, np.diff(pu[order]) != 0]
            top_host[pu[order][first]] = h.pair_keys[order][first] & _HOST_MASK
        active = ctx.active
        peers = pd.DataFrame(
            {"peer": top_host[active], "x": out["unique_destination_computers"][active]}
        )
        median = peers.groupby("peer")["x"].transform("median")
        mad = (peers["x"] - median).abs().groupby(peers["peer"]).transform("median")
        deviation = np.zeros(n)
        deviation[active] = ((peers["x"] - median) / (1.4826 * mad + 1)).to_numpy()
        result["peer_destination_deviation"] = deviation
        return result

    def _update_history(self, ctx: _Context, out: dict[str, np.ndarray]) -> None:
        """Fold today into the history. Called only after today's rows are final."""
        h, n, active = self.history, ctx.n, ctx.active
        h.host_users = _grow(h.host_users, len(self.hosts))
        np.add.at(h.host_users, ctx.dst_host[ctx.new_dst], 1)
        h.dst_pairs.add(ctx.dst_keys)
        h.auth_pairs.add(ctx.auth_keys)
        h.triples.add(ctx.triple_keys)
        h.pair_keys, h.pair_counts = _sum_by_key(
            np.concatenate([h.pair_keys, ctx.dst_keys]),
            np.concatenate([h.pair_counts, ctx.dst_counts]),
        )
        h.user_hours = _grow(h.user_hours, n)
        np.add.at(h.user_hours, (ctx.hour_user, ctx.hour), ctx.hour_counts)
        np.add.at(h.global_hours, ctx.hour, ctx.hour_counts)
        h.day_type = _grow(h.day_type, n)
        col = 2 if (ctx.day % 7) in self.cfg.weekend_days else 0
        h.day_type[active, col] += ctx.total[active]
        h.day_type[active, col + 1] += 1
        for z_name, base in _Z_FEATURES.items():
            state = h.welford[z_name]
            x = out[base][active]
            count = state[active, 0] + 1
            delta = x - state[active, 1]
            mean = state[active, 1] + delta / count
            state[active, 2] += delta * (x - mean)
            state[active, 0] = count
            state[active, 1] = mean


# Public names for the streaming scorer (Phase 10), which reuses the builder.
FeatureBuilder = _Builder
DayAccumulator = _Day
HOST_BITS = _HOST_BITS
INT_COLUMNS = frozenset(_INT_COLUMNS)
Z_FEATURES = dict(_Z_FEATURES)
READ_COLUMNS = list(_READ_COLUMNS)


def feed_days(
    builder: _Builder,
    parquet_dir: Path,
    days: Sequence[int],
    population: str = "users_only",
    batch_rows: int = 1_000_000,
    memory: PeakMemory | None = None,
) -> list[pd.DataFrame]:
    """Run ``builder`` over ``days`` in order; one feature frame per non-empty day."""
    row_filter = ds.field("source_account_type").isin(list(POLICIES[population]))
    frames = []
    for day in days:
        acc = _Day()
        for batch in iter_auth_batches(parquet_dir, day, _READ_COLUMNS, batch_rows, row_filter):
            builder.add_batch(day, batch, acc)
            if memory is not None:
                memory.sample()
        if not acc.events:
            logger.warning("feature_day_empty", extra=fields(day=day))
            continue
        frames.append(builder.finish_day(day, acc))
        logger.info(
            "feature_day_done",
            extra=fields(day=day, events=acc.events, user_days=len(frames[-1])),
        )
    return frames


def build_user_day_features(
    parquet_dir: Path,
    first_day: int,
    last_day: int,
    population: str = "users_only",
    batch_rows: int = 1_000_000,
    memory: PeakMemory | None = None,
    cfg: FeaturesConfig | None = None,
) -> pd.DataFrame:
    """Build features for every user-day in ``[first_day, last_day]``.

    Only source accounts whose type is kept by ``population`` (see
    :data:`sentinelgraph.ingest.accounts.POLICIES`) are scored. History starts
    at ``first_day``.
    """
    if population not in POLICIES:
        raise ValueError(f"Unknown population {population!r}; choose from {sorted(POLICIES)}")
    days = [d for d in available_days(parquet_dir) if first_day <= d <= last_day]
    if not days:
        raise ValueError(f"No ingested days between {first_day} and {last_day}")
    builder = _Builder(cfg or FeaturesConfig())
    frames = feed_days(builder, parquet_dir, days, population, batch_rows, memory)
    return pd.concat(frames, ignore_index=True)


def feature_settings(
    population: str, first_day: int, last_day: int, cfg: FeaturesConfig
) -> dict[str, Any]:
    """What a stored table was built with; any difference means a rebuild."""
    return {
        "feature_version": FEATURE_VERSION,
        "first_day": first_day,
        "last_day": last_day,
        "population": population,
        "features_config": cfg.model_dump(mode="json", exclude={"risk_weights"}),
    }


def write_user_day_features(
    parquet_dir: Path,
    output_dir: Path,
    first_day: int,
    last_day: int,
    population: str = "users_only",
    cfg: FeaturesConfig | None = None,
) -> tuple[Path, dict[str, Any]]:
    """Build the user-day features and write them with a JSON manifest."""
    cfg = cfg or FeaturesConfig()
    started = time.perf_counter()
    memory = PeakMemory()
    features = build_user_day_features(
        parquet_dir, first_day, last_day, population, memory=memory, cfg=cfg
    )
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / USER_DAY_FILE
    features.to_parquet(path, index=False)
    manifest: dict[str, Any] = {
        **feature_settings(population, first_day, last_day, cfg),
        "parquet_dir": str(parquet_dir),
        "days": sorted(int(d) for d in features["day"].unique()),
        "user_days": len(features),
        "users": int(features["user"].nunique()),
        "columns": list(features.columns),
        "runtime_seconds": round(time.perf_counter() - started, 2),
        "peak_rss_mb": memory.peak_mb,
        "sentinelgraph_version": __version__,
        "git_commit": git_commit(),
    }
    (output_dir / FEATURES_MANIFEST).write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8", newline="\n"
    )
    logger.info("features_written", extra=fields(path=path, user_days=len(features)))
    return path, manifest


def load_user_day_features(path: Path, columns: Sequence[str] | None = None) -> pd.DataFrame:
    """Load a table written by :func:`write_user_day_features`."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"No feature table at {path}; run `sentinelgraph build-features`.")
    return pd.read_parquet(path, columns=list(columns) if columns else None)
