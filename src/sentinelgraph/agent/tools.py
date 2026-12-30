"""The agent's four tools and the data behind them.

* ``get_user_timeline(user, start, end)``: the user's authentication events,
  each with a stable event ID.
* ``get_user_baseline(user)``: the user's own earlier days against the alert day.
* ``get_graph_path(user, window)``: the anomalous host-to-host hops (Phase 5).
* ``search_attack(query)``: the Phase 8 ATT&CK retriever.

An investigation never sees the future: every tool is clipped to the end of the
alert's day, and the baseline uses earlier days only.

**Event IDs** are ``E<day>-<8 hex>``: a hash of the user, the day and the
event's position among that user's events of the day, in a fixed sort order
(timestamp, then every other column). The same data always gives the same IDs.

Every tool output is recorded in a :class:`Session` (event IDs, technique IDs,
numbers and clock times), which the post-check compares the report against.
"""

import hashlib
import json
import math
import re
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from sentinelgraph.agent.text import CLOCK, EVENT_ID, numbers_in
from sentinelgraph.config.settings import STATUS_FAIL, Settings
from sentinelgraph.explain.reasons import Explanation
from sentinelgraph.features.daily import FEATURE_COLUMNS
from sentinelgraph.ingest.chunked import SECONDS_PER_DAY
from sentinelgraph.utils.logging_utils import fields, get_logger

logger = get_logger(__name__)

SORT_COLUMNS = [
    "timestamp",
    "source_computer",
    "destination_computer",
    "destination_user",
    "authentication_type",
    "logon_type",
    "authentication_orientation",
    "status",
]
GROUP_COLUMNS = [
    "source_computer",
    "destination_computer",
    "destination_user",
    "authentication_type",
    "logon_type",
    "authentication_orientation",
    "status",
]
SHORT = {
    "source_computer": "src",
    "destination_computer": "dst",
    "destination_user": "dst_user",
    "authentication_type": "auth_type",
    "logon_type": "logon_type",
    "authentication_orientation": "orientation",
    "status": "status",
}


def num(x: Any) -> Any:
    """Round floats to 4 significant digits; leave ints and everything else alone."""
    if isinstance(x, bool | int | np.integer):
        return int(x)
    if isinstance(x, float | np.floating):
        v = float(x)
        if not math.isfinite(v):
            return None
        if v == 0 or v.is_integer():
            return int(v) if abs(v) < 2**53 else v
        return float(f"{v:.4g}")
    return x


def clock(ts: int) -> str:
    """``d15 03:12:44`` for a LANL timestamp (seconds from the start)."""
    day, rest = divmod(int(ts), SECONDS_PER_DAY)
    return f"d{day} {rest // 3600:02d}:{rest % 3600 // 60:02d}:{rest % 60:02d}"


def _records(frame: pd.DataFrame) -> list[dict[str, Any]]:
    return [{str(k): v for k, v in r.items()} for r in frame.to_dict("records")]


def event_ids(user: str, day: int, n: int) -> list[str]:
    return [
        f"E{day}-" + hashlib.sha1(f"{user}|{day}|{i}".encode()).hexdigest()[:8] for i in range(n)
    ]


def with_event_ids(events: pd.DataFrame, user: str, day: int) -> pd.DataFrame:
    """One user's events of one day, sorted, with their event IDs."""
    out = events.sort_values(SORT_COLUMNS, kind="stable", ignore_index=True)
    out["event_id"] = event_ids(user, day, len(out))
    return out


@dataclass
class Alert:
    """One alert: a user-day ranked in the top ``K`` of its day by the detector."""

    alert_id: str
    split: str
    user: str
    day: int
    score: float
    rank: int
    explanation: Explanation

    def payload(self, signal: str, signal_basis: str) -> dict[str, Any]:
        """What the model is told about the alert (all of it citable)."""
        return {
            "alert_id": self.alert_id,
            "user": self.user,
            "day": self.day,
            "day_start": self.day * SECONDS_PER_DAY,
            "day_end": (self.day + 1) * SECONDS_PER_DAY,
            "detector_score": num(self.score),
            "rank_in_day": self.rank,
            "signal": signal,
            "signal_basis": signal_basis,
            "top_reasons": [
                {
                    "feature": r.feature,
                    "direction": r.direction,
                    "value": num(r.value),
                    "user_median": num(r.user_median),
                    "robust_z": num(r.robust_z),
                    "population_tail_share": num(r.fit_tail_share),
                    "share_of_score": num(r.share),
                    "text": r.text,
                }
                for r in self.explanation.reasons
            ],
        }


@dataclass
class Session:
    """What the tools have returned in one investigation."""

    event_ids: set[str] = field(default_factory=set)
    techniques: dict[str, dict[str, str]] = field(default_factory=dict)  # id -> name, url
    hops: set[tuple[str, str]] = field(default_factory=set)  # (source, destination)
    numbers: set[float] = field(default_factory=set)
    clocks: set[str] = field(default_factory=set)
    calls: list[dict[str, Any]] = field(default_factory=list)

    def record(self, data: Any) -> None:
        """Remember every ID, number and clock time in a tool output (or the alert).

        Technique descriptions are skipped: their numbers say nothing about the alert.
        """
        if isinstance(data, dict):
            for key, value in data.items():
                if key != "description":
                    self.record(value)
        elif isinstance(data, list | tuple):
            for value in data:
                self.record(value)
        elif isinstance(data, bool):
            return
        elif isinstance(data, int | float):
            if math.isfinite(data):
                self.numbers.add(float(data))
        elif isinstance(data, str):
            self.event_ids.update(EVENT_ID.findall(data))
            for c in CLOCK.findall(data):
                self.clocks.update({c, c[:5]} if len(c) == 8 else {c})
            self.numbers.update(numbers_in(data))


class TimelineArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")
    user: str
    start: int = Field(description="Start, in seconds from the start of the data (inclusive).")
    end: int = Field(description="End, in seconds (exclusive). Day d is [d*86400, (d+1)*86400).")


class BaselineArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")
    user: str


class PathArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")
    user: str
    window: str = Field(description="A day or an inclusive day range, e.g. '15' or '14-15'.")


class SearchArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")
    query: str = Field(description="Plain-language description of the observed behaviour.")


TOOL_ARGS: dict[str, type[BaseModel]] = {
    "get_user_timeline": TimelineArgs,
    "get_user_baseline": BaselineArgs,
    "get_graph_path": PathArgs,
    "search_attack": SearchArgs,
}
TOOL_DESCRIPTIONS = {
    "get_user_timeline": (
        "The user's authentication events between start and end (seconds; at most a few "
        "days, never after the alert's day). Returns totals and event rows, each with an "
        "event_id to cite. On busy days identical events are grouped: each group has a "
        "count and its first and last event_id."
    ),
    "get_user_baseline": (
        "The user's own earlier days (before the alert day) against the alert day: for "
        "every behavioural feature, the user's median, the alert-day value and the "
        "population median."
    ),
    "get_graph_path": (
        "The user's anomalous machine-to-machine hops in a day window (no later than the "
        "alert day), in time order, with each hop's surprise score and the event_id of "
        "its first use."
    ),
    "search_attack": (
        "Search MITRE ATT&CK Enterprise for techniques matching a description of the "
        "behaviour. Only techniques returned here may be cited in the report."
    ),
}


def tool_specs() -> list[dict[str, Any]]:
    """Name, description and JSON schema of each tool (provider-neutral)."""
    specs = []
    for name, model in TOOL_ARGS.items():
        schema = model.model_json_schema()
        schema.pop("title", None)
        for prop in schema.get("properties", {}).values():
            prop.pop("title", None)
        schema["additionalProperties"] = False
        specs.append({"name": name, "description": TOOL_DESCRIPTIONS[name], "parameters": schema})
    return specs


def parse_window(window: str) -> tuple[int, int]:
    match = re.fullmatch(r"\s*d?(\d+)\s*(?:-\s*d?(\d+)\s*)?", str(window))
    if not match:
        raise ValueError(f"window must look like '15' or '14-15', not {window!r}")
    first = int(match.group(1))
    last = int(match.group(2)) if match.group(2) else first
    if last < first:
        raise ValueError("window end is before its start")
    return first, last


class GraphData:
    """The Phase 5 edge tables, for path reconstruction."""

    def __init__(self, edges: pd.DataFrame, edge_scores: pd.DataFrame, cfg: Any, first_day: int):
        self.edges, self.edge_scores, self.cfg, self.first_day = edges, edge_scores, cfg, first_day
        self._thresholds: dict[int, float] = {}

    def threshold(self, before_day: int) -> float:
        from sentinelgraph.graph.paths import surprise_threshold

        if before_day not in self._thresholds:
            self._thresholds[before_day] = surprise_threshold(
                self.edge_scores, self.first_day, before_day, self.cfg.path_edge_quantile
            )
        return self._thresholds[before_day]

    def hops(self, user: str, first: int, last: int) -> tuple[pd.DataFrame, float]:
        from sentinelgraph.graph.paths import reconstruct_path

        threshold = self.threshold(first)
        days = list(range(first, last + 1))
        path = reconstruct_path(
            user, days, self.edges, self.edge_scores, threshold, self.cfg.path_max_edges
        )
        return path, threshold


class InvestigationContext:
    """Data shared by every investigation of a run."""

    def __init__(
        self,
        settings: Settings,
        parquet_dir: Path,
        features: pd.DataFrame,
        graph: GraphData | None,
        search: Callable[[str, int], list[dict[str, Any]]] | None,
        search_mode: str,
    ) -> None:
        self.settings = settings
        self.cfg = settings.agent
        self.parquet_dir = Path(parquet_dir)
        self.features = features
        self.graph = graph
        self._search = search
        self.search_mode = search_mode
        self._events: dict[tuple[str, int], pd.DataFrame] = {}
        fit = settings.evaluation.splits["fit"]
        fit_rows = features[features["day"].between(*fit)]
        self.population_median = {
            c: float(fit_rows[c].median()) for c in FEATURE_COLUMNS if c in fit_rows
        }

    # ------------------------------------------------------------------ data
    def prefetch(self, day: int, users: Iterable[str]) -> None:
        """Load one day's events for many users in a single scan."""
        import pyarrow.dataset as ds

        from sentinelgraph.ingest.dataset import auth_dataset

        wanted = sorted({u for u in users if (u, day) not in self._events})
        if not wanted:
            return
        flt = (ds.field("day") == day) & ds.field("source_user").isin(wanted)
        frame: pd.DataFrame = auth_dataset(self.parquet_dir).to_table(filter=flt).to_pandas()
        groups = dict(tuple(frame.groupby("source_user", sort=False))) if len(frame) else {}
        for user in wanted:
            mine = groups.get(user, frame.iloc[0:0])
            self._events[(user, day)] = with_event_ids(mine, user, day)

    def user_events(self, user: str, day: int) -> pd.DataFrame:
        if (user, day) not in self._events:
            self.prefetch(day, [user])
        return self._events[(user, day)]

    def forget(self, day: int) -> None:
        """Drop cached events of ``day`` (memory stays bounded on long runs)."""
        for key in [k for k in self._events if k[1] == day]:
            del self._events[key]

    def signal(self, alert: Alert) -> tuple[str, str]:
        """``weak`` when no high reason is rarer than ``weak_tail_share`` of the
        fit-window population and the graph shows no anomalous hop that day."""
        rare = [
            r
            for r in alert.explanation.reasons
            if r.direction == "high" and r.fit_tail_share <= self.cfg.weak_tail_share
        ]
        hops = 0
        if self.graph is not None:
            hops = len(self.graph.hops(alert.user, alert.day, alert.day)[0])
        share = f"{self.cfg.weak_tail_share:g}"
        basis = (
            f"{len(rare)} high reason(s) seen in at most {share} of the population's "
            f"user-days; {hops} anomalous graph hop(s) on the alert day"
        )
        return ("weak" if not rare and hops == 0 else "clear"), basis

    # ----------------------------------------------------------------- tools
    def run_tool(
        self, name: str, args: dict[str, Any], alert: Alert, session: Session
    ) -> tuple[str, bool]:
        """Run one tool call; returns (JSON text, is_error). Errors are not raised."""
        session.calls.append({"tool": name, "args": args})
        model = TOOL_ARGS.get(name)
        if model is None:
            return json.dumps({"error": f"unknown tool {name!r}"}), True
        try:
            parsed = model.model_validate(args)
            result = getattr(self, name)(alert, **parsed.model_dump())
        except ValidationError as exc:
            return json.dumps(
                {"error": f"invalid arguments: {exc.errors(include_url=False)}"}
            ), True
        except (ValueError, FileNotFoundError, RuntimeError) as exc:
            return json.dumps({"error": str(exc)}), True
        session.record(result)
        if name == "get_graph_path":
            session.hops.update((s["src"], s["dst"]) for s in result["path"])
        if name == "search_attack":
            for hit in result["techniques"]:
                session.techniques[hit["technique_id"]] = {"name": hit["name"], "url": hit["url"]}
        return json.dumps(result, separators=(",", ":")), False

    def get_user_timeline(self, alert: Alert, user: str, start: int, end: int) -> dict[str, Any]:
        limit_end = (alert.day + 1) * SECONDS_PER_DAY
        note = []
        if end > limit_end:
            end = limit_end
            note.append("end clipped to the end of the alert day")
        if end <= start:
            raise ValueError("end must be after start (and start before the end of the alert day)")
        first, last = max(start, 0) // SECONDS_PER_DAY, (end - 1) // SECONDS_PER_DAY
        if last - first + 1 > self.cfg.timeline_max_days:
            first = last - self.cfg.timeline_max_days + 1
            start = first * SECONDS_PER_DAY
            note.append(f"start moved to day {first}: at most {self.cfg.timeline_max_days} days")
        parts = [self.user_events(user, d) for d in range(first, last + 1)]
        events = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()
        if len(events):
            events = events[events["timestamp"].between(start, end - 1)]
        out: dict[str, Any] = {
            "user": user,
            "start": start,
            "end": end,
            "events": len(events),
        }
        if note:
            out["note"] = "; ".join(note)
        if events.empty:
            out["rows"] = []
            return out
        status = events["status"].astype(str)
        fails = status == STATUS_FAIL
        streak = best = 0
        after = False
        for failed in fails:
            streak = streak + 1 if failed else 0
            best = max(best, streak)
        run = 0
        for failed in fails:
            if failed:
                run += 1
            else:
                after = after or run >= 3
                run = 0
        out.update(
            {
                "failures": int(fails.sum()),
                "longest_failure_streak": best,
                "success_after_3_or_more_failures": after,
                "distinct_sources": int(events["source_computer"].nunique()),
                "distinct_destinations": int(events["destination_computer"].nunique()),
                "first_time": clock(events["timestamp"].min()),
                "last_time": clock(events["timestamp"].max()),
                "by_auth_type": events["authentication_type"].value_counts().to_dict(),
                "by_logon_type": events["logon_type"].value_counts().to_dict(),
                "by_orientation": events["authentication_orientation"].value_counts().to_dict(),
            }
        )
        if len(events) <= self.cfg.timeline_limit:
            out["grouped"] = False
            out["rows"] = [
                {"event_id": r["event_id"], "time": clock(r["timestamp"])}
                | {SHORT[c]: str(r[c]) for c in GROUP_COLUMNS}
                for r in _records(events)
            ]
            return out
        groups = (
            events.groupby(GROUP_COLUMNS, sort=False, dropna=False)
            .agg(
                count=("event_id", "size"),
                first_ts=("timestamp", "min"),
                last_ts=("timestamp", "max"),
                first_event_id=("event_id", "first"),
                last_event_id=("event_id", "last"),
            )
            .reset_index()
        )
        # Rarest kinds of event first (they say most), then shown in time order.
        keep = groups.sort_values(["count", "first_ts"], kind="stable").head(
            self.cfg.timeline_limit
        )
        keep = keep.sort_values(["first_ts", "first_event_id"], kind="stable")
        out["grouped"] = True
        out["groups"] = len(groups)
        out["groups_omitted"] = len(groups) - len(keep)
        out["rows"] = [
            {
                "first_event_id": g["first_event_id"],
                "last_event_id": g["last_event_id"],
                "count": int(g["count"]),
                "first_time": clock(g["first_ts"]),
                "last_time": clock(g["last_ts"]),
            }
            | {SHORT[c]: str(g[c]) for c in GROUP_COLUMNS}
            for g in _records(keep)
        ]
        return out

    def get_user_baseline(self, alert: Alert, user: str) -> dict[str, Any]:
        history = self.settings.explain.history_days
        mine = self.features[self.features["user"] == user]
        past = mine[mine["day"].between(alert.day - history, alert.day - 1)]
        today = mine[mine["day"] == alert.day]
        rows = []
        for c in FEATURE_COLUMNS:
            if c not in mine:
                continue
            rows.append(
                {
                    "feature": c,
                    "user_median": num(float(past[c].median())) if len(past) else None,
                    "alert_day": num(float(today[c].iloc[0])) if len(today) else None,
                    "population_median": num(self.population_median.get(c)),
                }
            )
        return {
            "user": user,
            "alert_day": alert.day,
            "baseline_days": f"{alert.day - history}-{alert.day - 1}",
            "active_days_in_baseline": int(past["day"].nunique()),
            "features": rows,
        }

    def get_graph_path(self, alert: Alert, user: str, window: str) -> dict[str, Any]:
        if self.graph is None:
            raise RuntimeError("graph tables are not built; run `sentinelgraph build-graph`")
        first, last = parse_window(window)
        note = None
        if last > alert.day:
            last, note = alert.day, "window clipped to the alert day"
        if first > last:
            raise ValueError("the window starts after the alert day")
        hops, threshold = self.graph.hops(user, first, last)
        steps = []
        for i, h in enumerate(_records(hops), start=1):
            events = self.user_events(user, int(h["day"]))
            match = events[
                (events["source_computer"] == h["src"])
                & (events["destination_computer"] == h["dst"])
                & (events["timestamp"] == h["time"])
            ]
            steps.append(
                {
                    "hop": i,
                    "time": clock(int(h["time"])),
                    "src": str(h["src"]),
                    "dst": str(h["dst"]),
                    "events": int(h["events"]),
                    "surprise": num(float(h["surprise"])),
                    "first_event_id": str(match["event_id"].iloc[0]) if len(match) else None,
                }
            )
        hosts = set(hops["src"]) | set(hops["dst"]) if len(hops) else set()
        out = {
            "user": user,
            "window": f"{first}-{last}",
            "surprise_threshold": num(threshold),
            "hops": len(steps),
            "hosts": len(hosts),
            "path": steps,
        }
        if note:
            out["note"] = note
        return out

    def search_attack(self, alert: Alert, query: str) -> dict[str, Any]:
        if self._search is None:
            raise RuntimeError("no ATT&CK corpus; run `sentinelgraph attack-ingest`")
        hits = self._search(query, self.cfg.search_k)
        return {"query": query, "mode": self.search_mode, "techniques": hits}


def make_search(
    corpus: Any, retriever: Any, mode: str
) -> Callable[[str, int], list[dict[str, Any]]]:
    """A search function over the Phase 8 retriever with short descriptions."""

    def search(query: str, k: int) -> list[dict[str, Any]]:
        out = []
        for h in retriever.search(query, k=k, mode=mode):
            tech = corpus.techniques[h.technique_id]
            out.append(
                {
                    "technique_id": h.technique_id,
                    "name": h.name,
                    "tactics": h.tactics,
                    "url": h.url,
                    "description": " ".join(str(tech.description).split()[:60]),
                }
            )
        return out

    logger.info("agent_search_ready", extra=fields(mode=mode))
    return search
