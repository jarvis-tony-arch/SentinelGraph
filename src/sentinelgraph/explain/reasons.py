"""Per-alert explanations: exact feature contributions and plain-language reasons.

The explained detector is ECOD (or COPOD), the strongest model of Phase 6.
Its score is a sum of one term per feature, so the contributions are exact:
no sampling, no surrogate model, and they add up to the score. A feature's
contribution is measured against its typical term on the fit window (the
median), so a feature at its usual value contributes about zero. The excess
contributions still add up to the score, minus a constant.

Each reason compares today with two baselines:

* **The user's own history.** The median and MAD of the feature over the
  user's active days in the ``history_days`` days before (earlier days only,
  so nothing from the alert's own day or later is used), and a robust
  z-score ``(x - median) / (1.4826 * MAD)``. The scale has a floor (the
  fit-window MAD, or a tenth of its standard deviation) so a user with a
  perfectly flat history does not get an infinite z-score.
* **Everyone, on the fit window.** The share of fit-window user-days at or
  above (or at or below) today's value: ECOD's own tail probability.

This module never sees labels.
"""

from collections.abc import Sequence
from dataclasses import asdict, dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from sentinelgraph.config.settings import ExplainConfig
from sentinelgraph.features.daily import FEATURE_COLUMNS, FEATURE_FAMILIES
from sentinelgraph.models.detectors import COPODRanking, ECODRanking

FAMILY_OF = {f: fam for fam, cols in FEATURE_FAMILIES.items() for f in cols}
_COUNT, _SHARE, _NUMBER = "count", "share", "number"

# Plain-language phrase for each feature, with how to print its value. ``{v}``
# is the formatted value. Relative features (already against the user's own
# past or peers) get no "× the user's median" clause.
FEATURE_TEXT: dict[str, tuple[str, str]] = {
    "total_events": ("{v} authentication events", _COUNT),
    "success_events": ("{v} successful authentications", _COUNT),
    "failed_events": ("{v} failed authentications", _COUNT),
    "failure_rate": ("{v} of authentications failed", _SHARE),
    "cross_user_events": ("{v} logons as a different account", _COUNT),
    "failure_burst_max": ("{v} failures in a single 10-minute window", _COUNT),
    "active_time_span": ("active for {v} between first and last event", "hours"),
    "off_hours_share": ("{v} of activity in hours this user rarely used before", _SHARE),
    "night_share": ("{v} of activity in the network's quietest hours", _SHARE),
    "day_type_volume_ratio": ("{v}× this user's usual volume for this kind of day", _NUMBER),
    "burstiness": ("burstiness {v} (busiest 10-minute window against the average)", _NUMBER),
    "active_buckets": ("active in {v} different 10-minute windows", _COUNT),
    "first_seen_destinations": ("authenticated to {v} hosts never used before", _COUNT),
    "first_seen_auth_types": ("{v} authentication types never used before", _COUNT),
    "first_seen_src_dst_pairs": ("{v} source→destination pairs never used before", _COUNT),
    "rare_destinations": ("{v} destinations that at most 2 users had ever used", _COUNT),
    "unique_destination_computers": ("authenticated to {v} distinct hosts", _COUNT),
    "unique_source_computers": ("authenticated from {v} distinct source computers", _COUNT),
    "unique_authentication_types": ("used {v} distinct authentication types", _COUNT),
    "unique_logon_types": ("used {v} distinct logon types", _COUNT),
    "destination_entropy": ("destination entropy {v} bits (spread over many hosts)", _NUMBER),
    "ntlm_share": ("{v} of NTLM + Kerberos authentications used NTLM", _SHARE),
    "z_total_events": ("event volume {v} standard deviations from the user's own past", "z"),
    "z_unique_destinations": (
        "number of hosts {v} standard deviations from the user's own past",
        "z",
    ),
    "z_failed_events": ("failures {v} standard deviations from the user's own past", "z"),
    "peer_destination_deviation": (
        "number of hosts {v} robust deviations from peers sharing the user's usual host",
        "z",
    ),
}
RELATIVE_FEATURES = {
    "off_hours_share",
    "day_type_volume_ratio",
    "z_total_events",
    "z_unique_destinations",
    "z_failed_events",
    "peer_destination_deviation",
}


def format_value(feature: str, value: float) -> str:
    """Print a feature value in its own unit."""
    kind = FEATURE_TEXT.get(feature, ("", _NUMBER))[1]
    if kind == _COUNT:
        return f"{value:,.0f}"
    if kind == _SHARE:
        return f"{value:.0%}"
    if kind == "hours":
        return f"{value / 3600:.1f} h"
    if kind == "z":
        return f"{value:+.1f}"
    return f"{value:.2f}"


def _percent(p: float) -> str:
    """A small share as a short percentage: 0.02%, 0.4%, 12%."""
    pct = 100 * p
    if pct >= 10:
        return f"{pct:.0f}%"
    if pct >= 1:
        return f"{pct:.1f}%"
    digits = max(1, int(np.ceil(-np.log10(pct))) + 1) if pct > 0 else 2
    return f"{pct:.{digits}f}%"


@dataclass
class Reason:
    """One feature's part in an alert, with the numbers behind its sentence."""

    feature: str
    family: str
    value: float
    contribution: float  # excess over the feature's typical term on the fit window
    share: float  # of the alert's total positive excess
    direction: str  # "high" or "low"
    fit_tail_share: float  # share of fit-window user-days as extreme or more
    user_days: int  # earlier active days in the user's baseline
    user_median: float | None
    robust_z: float | None
    text: str


@dataclass
class Explanation:
    """An explained user-day: its score, rank and top reasons."""

    user: str
    day: int
    score: float
    reasons: list[Reason] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def reason_text(
    feature: str,
    value: float,
    direction: str,
    fit_tail_share: float,
    user_days: int,
    user_median: float | None,
    min_history_days: int,
    beyond_fit: bool = False,
) -> str:
    """The sentence: what happened, against the user's past, against everyone."""
    template = FEATURE_TEXT.get(feature, (f"{feature} = {{v}}", _NUMBER))[0]
    phrase = template.format(v=format_value(feature, value))
    parts = [phrase[0].upper() + phrase[1:]]
    if feature not in RELATIVE_FEATURES:
        if user_days == 0:
            parts.append("no earlier activity for this user to compare with")
        elif user_days < min_history_days:
            parts.append(f"only {user_days} earlier active day(s) for this user")
        elif user_median is not None and user_median > 0:
            ratio = value / user_median
            median = format_value(feature, user_median)
            parts.append(
                f"{ratio:.1f}× this user's median over the previous {user_days} active days "
                f"({median})"
            )
        else:
            parts.append(f"this user's median over the previous {user_days} active days is 0")
    if beyond_fit:
        side = "higher" if direction == "high" else "lower"
        parts.append(f"{side} than every fit-window user-day")
    else:
        side = "top" if direction == "high" else "bottom"
        parts.append(f"{side} {_percent(fit_tail_share)} of fit-window user-days")
    return ", ".join(parts[:-1]) + "; " + parts[-1] + "."


def user_baselines(
    rows: pd.DataFrame,
    history: pd.DataFrame,
    features: Sequence[str],
    history_days: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Median, MAD and count of each feature over each row's user's earlier days.

    Only days ``day - history_days`` to ``day - 1`` count. Returns arrays of
    shape (rows, features), (rows, features) and (rows,); NaN without history.
    """
    keys = rows[["user", "day"]].reset_index(drop=True).assign(_row=lambda d: d.index)
    past = history[["user", "day", *features]].rename(columns={"day": "_day"})
    joined = keys.merge(past, on="user", how="inner")
    keep = (joined["_day"] < joined["day"]) & (joined["_day"] >= joined["day"] - history_days)
    joined = joined[keep]
    n, k = len(rows), len(features)
    median = np.full((n, k), np.nan)
    mad = np.full((n, k), np.nan)
    count = np.zeros(n, dtype=int)
    if joined.empty:
        return median, mad, count
    grouped = joined.groupby("_row")[list(features)]
    med = grouped.median()
    dev = (joined[list(features)] - med.loc[joined["_row"]].to_numpy()).abs()
    mads = dev.groupby(joined["_row"].to_numpy()).median()
    median[med.index.to_numpy()] = med.to_numpy()
    mad[mads.index.to_numpy()] = mads.to_numpy()
    sizes = joined.groupby("_row").size()
    count[sizes.index.to_numpy()] = sizes.to_numpy()
    return median, mad, count


class AlertExplainer:
    """Fit ECOD/COPOD on the fit window; explain any user-days with top reasons."""

    def __init__(self, cfg: ExplainConfig, features: Sequence[str] = FEATURE_COLUMNS) -> None:
        self.cfg = cfg
        self.features = list(features)
        maker = ECODRanking if cfg.detector == "ecod" else COPODRanking
        self.model: ECODRanking | COPODRanking = maker(self.features)
        self._typical = np.zeros(len(self.features))
        self._scale_floor = np.ones(len(self.features))
        self._fit_median = np.zeros(len(self.features))

    def fit(self, fit_rows: pd.DataFrame) -> "AlertExplainer":
        self.model.fit(fit_rows, 0)
        self._typical = np.median(self.model.contributions(fit_rows), axis=0)
        x = fit_rows[self.features].to_numpy(dtype=float)
        self._fit_median = np.median(x, axis=0)
        mad = np.median(np.abs(x - self._fit_median), axis=0) * 1.4826
        floor = np.where(mad > 0, mad, 0.1 * x.std(axis=0))
        self._scale_floor = np.where(floor > 0, floor, 1.0)
        return self

    @property
    def fit_median(self) -> pd.Series:
        """Fit-window median of each feature (used by the deletion check)."""
        return pd.Series(self._fit_median, index=self.features)

    def score(self, rows: pd.DataFrame) -> np.ndarray:
        return self.model.score(rows)

    def contributions(self, rows: pd.DataFrame) -> np.ndarray:
        """Excess per-feature terms; each row sums to ``score - sum(typical)``."""
        out: np.ndarray = self.model.contributions(rows) - self._typical
        return out

    def explain(self, rows: pd.DataFrame, history: pd.DataFrame) -> list[Explanation]:
        """Top reasons for each row. ``history`` holds the users' feature rows (any days)."""
        rows = rows.reset_index(drop=True)
        users = rows["user"].astype(str).to_numpy()
        days = rows["day"].to_numpy(dtype=int)
        n_fit = self.model.n_fit
        k = self.cfg.top_reasons
        excess = self.contributions(rows)
        score = self.score(rows)
        left, right = self.model.tail_probabilities(rows)
        median, mad, count = user_baselines(rows, history, self.features, self.cfg.history_days)
        values = rows[self.features].to_numpy(dtype=float)
        scale = np.fmax(1.4826 * mad, self._scale_floor)
        robust_z = (values - median) / scale
        out = []
        for i in range(len(rows)):
            positive = np.clip(excess[i], 0, None)
            total = positive.sum()
            # ECOD's terms saturate beyond the fit window's range, so ties are
            # common among extreme features; the user's own robust z breaks them.
            tie = np.nan_to_num(np.abs(robust_z[i]), nan=0.0)
            ranked = np.lexsort((-tie, -np.round(excess[i], 9)))
            order = [j for j in ranked[:k] if excess[i, j] > 0]
            reasons = []
            for j in order:
                feature = self.features[j]
                high = right[i, j] <= left[i, j]
                tail = float(right[i, j] if high else left[i, j])
                beyond = round(tail * (n_fit + 1)) <= 1  # no fit-window day as extreme
                user_median = None if np.isnan(median[i, j]) else float(median[i, j])
                z = None if np.isnan(robust_z[i, j]) else float(robust_z[i, j])
                reasons.append(
                    Reason(
                        feature=feature,
                        family=FAMILY_OF.get(feature, "other"),
                        value=float(values[i, j]),
                        contribution=float(excess[i, j]),
                        share=float(excess[i, j] / total) if total > 0 else 0.0,
                        direction="high" if high else "low",
                        fit_tail_share=tail,
                        user_days=int(count[i]),
                        user_median=user_median,
                        robust_z=z,
                        text=reason_text(
                            feature,
                            float(values[i, j]),
                            "high" if high else "low",
                            tail,
                            int(count[i]),
                            user_median,
                            self.cfg.min_history_days,
                            beyond,
                        ),
                    )
                )
            out.append(
                Explanation(
                    user=users[i],
                    day=int(days[i]),
                    score=float(score[i]),
                    reasons=reasons,
                )
            )
        return out
