"""LLM providers behind one small interface, plus the offline template.

Each provider keeps the conversation in its own wire format (Anthropic
content blocks, OpenAI chat messages) and turns every model reply into a
:class:`Turn`: text, tool calls, token usage and the model that answered.

* ``anthropic``: the Messages API through the official ``anthropic`` SDK.
  Thinking is adaptive (the model default), effort is set explicitly, tool
  schemas are strict, the prompt prefix is cached, and by default a refused
  request falls back server-side to another model.
* ``openai`` and ``ollama``: Chat Completions through the official ``openai``
  SDK; Ollama is reached through its OpenAI-compatible endpoint.
* ``template``: no model at all. It calls the tools in a fixed order and fills
  the report from their outputs, so the loop, the tools and the post-check run
  in tests and CI without a key or a network.

The SDKs are an optional extra: ``pip install -e .[agent]``.
"""

import json
from dataclasses import dataclass, field
from typing import Any, Protocol

from sentinelgraph.config.settings import AgentConfig

EXTRA_HINT = "The agent providers need the agent extra: pip install -e .[agent]"
FALLBACK_BETA = "server-side-fallback-2026-07-01"
OLLAMA_URL = "http://localhost:11434/v1"


class ProviderError(RuntimeError):
    """The model could not produce a usable reply (refusal, cut-off, API error)."""


@dataclass
class ToolCall:
    id: str
    name: str
    args: dict[str, Any]
    error: str | None = None  # arguments that were not valid JSON


@dataclass
class TurnUsage:
    input_tokens: int = 0
    output_tokens: int = 0
    cache_read_tokens: int = 0
    cache_write_tokens: int = 0


@dataclass
class Turn:
    text: str
    calls: list[ToolCall] = field(default_factory=list)
    usage: TurnUsage = field(default_factory=TurnUsage)
    model: str = ""


class Provider(Protocol):
    name: str
    model: str

    def start(
        self, system: str, user: str, tools: list[dict[str, Any]], alert: dict[str, Any]
    ) -> None: ...

    def step(self) -> Turn: ...

    def add_tool_results(self, results: list[tuple[str, str, bool]]) -> None: ...

    def add_user(self, text: str) -> None: ...


def _import(module: str) -> Any:
    try:
        return __import__(module)
    except ImportError as exc:  # pragma: no cover - depends on the environment
        raise RuntimeError(EXTRA_HINT) from exc


def _api_errors(module: str) -> tuple[type[BaseException], ...]:
    """The SDK's base API error, or nothing if the SDK is absent (a test client)."""
    try:
        sdk = __import__(module)
    except ImportError:
        return ()
    return (sdk.APIError,) if module == "anthropic" else (sdk.OpenAIError,)


class AnthropicProvider:
    name = "anthropic"

    def __init__(self, cfg: AgentConfig, client: Any = None) -> None:
        self.cfg = cfg
        self.model = cfg.resolved_model()
        if client is None:
            anthropic = _import("anthropic")
            kwargs: dict[str, Any] = {"timeout": cfg.timeout_seconds}
            if cfg.base_url:
                kwargs["base_url"] = cfg.base_url
            client = anthropic.Anthropic(**kwargs)
        self.client = client
        self.messages: list[dict[str, Any]] = []

    def start(
        self, system: str, user: str, tools: list[dict[str, Any]], alert: dict[str, Any]
    ) -> None:
        self.system = system
        self.tools = [
            {
                "name": t["name"],
                "description": t["description"],
                "input_schema": t["parameters"],
                "strict": True,
            }
            for t in tools
        ]
        self.messages = [{"role": "user", "content": user}]

    def _create(self) -> Any:
        kwargs: dict[str, Any] = {
            "model": self.model,
            "max_tokens": self.cfg.max_tokens,
            "system": self.system,
            "messages": self.messages,
            "tools": self.tools,
            "output_config": {"effort": self.cfg.effort},
            "cache_control": {"type": "ephemeral"},
        }
        if self.cfg.anthropic_fallbacks:
            return self.client.beta.messages.create(
                **kwargs, betas=[FALLBACK_BETA], fallbacks="default"
            )
        return self.client.messages.create(**kwargs)

    def step(self) -> Turn:
        errors = _api_errors("anthropic")
        for _ in range(3):
            try:
                response = self._create()
            except errors as exc:
                raise ProviderError(f"Anthropic API error: {exc}") from exc
            # A strict tool call that broke its schema: discard it and ask again.
            if response.stop_reason != "schema_enforcement_failed":
                break
        stop = response.stop_reason
        if stop == "refusal":
            details = getattr(response, "stop_details", None)
            category = getattr(details, "category", None) if details else None
            raise ProviderError(f"the model refused (category {category})")
        if stop not in ("tool_use", "end_turn"):
            raise ProviderError(f"the model stopped early: {stop}")
        # Keep every block (thinking included) unchanged for the next request.
        self.messages.append({"role": "assistant", "content": response.content})
        calls = []
        if stop == "tool_use":
            calls = [
                ToolCall(b.id, b.name, dict(b.input))
                for b in response.content
                if b.type == "tool_use"
            ]
        text = "".join(b.text for b in response.content if b.type == "text")
        u = response.usage
        usage = TurnUsage(
            input_tokens=u.input_tokens or 0,
            output_tokens=u.output_tokens or 0,
            cache_read_tokens=getattr(u, "cache_read_input_tokens", 0) or 0,
            cache_write_tokens=getattr(u, "cache_creation_input_tokens", 0) or 0,
        )
        return Turn(text=text, calls=calls, usage=usage, model=str(response.model))

    def add_tool_results(self, results: list[tuple[str, str, bool]]) -> None:
        # All results of one turn go back in a single user message.
        self.messages.append(
            {
                "role": "user",
                "content": [
                    {"type": "tool_result", "tool_use_id": i, "content": c, "is_error": e}
                    for i, c, e in results
                ],
            }
        )

    def add_user(self, text: str) -> None:
        self.messages.append({"role": "user", "content": text})


class OpenAICompatibleProvider:
    """OpenAI Chat Completions, or any server speaking it (Ollama)."""

    def __init__(self, cfg: AgentConfig, client: Any = None) -> None:
        self.cfg = cfg
        self.name: str = cfg.provider
        self.model = cfg.resolved_model()
        if client is None:
            openai = _import("openai")
            kwargs: dict[str, Any] = {"timeout": cfg.timeout_seconds}
            if cfg.provider == "ollama":
                kwargs["base_url"] = cfg.base_url or OLLAMA_URL
                kwargs["api_key"] = "ollama"  # required by the SDK, ignored by Ollama
            elif cfg.base_url:
                kwargs["base_url"] = cfg.base_url
            client = openai.OpenAI(**kwargs)
        self.client = client
        self.messages: list[dict[str, Any]] = []

    def start(
        self, system: str, user: str, tools: list[dict[str, Any]], alert: dict[str, Any]
    ) -> None:
        self.tools = [{"type": "function", "function": t} for t in tools]
        self.messages = [{"role": "system", "content": system}, {"role": "user", "content": user}]

    def step(self) -> Turn:
        errors = _api_errors("openai")
        limit = "max_tokens" if self.name == "ollama" else "max_completion_tokens"
        try:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=self.messages,
                tools=self.tools,
                **{limit: self.cfg.max_tokens},
            )
        except errors as exc:
            raise ProviderError(f"{self.name} API error: {exc}") from exc
        choice = response.choices[0]
        if choice.finish_reason in ("length", "content_filter"):
            raise ProviderError(f"the model stopped early: {choice.finish_reason}")
        message = choice.message
        calls, wire = [], []
        for c in message.tool_calls or []:
            try:
                args = json.loads(c.function.arguments or "{}")
                error = None if isinstance(args, dict) else "arguments are not a JSON object"
            except json.JSONDecodeError as exc:
                args, error = {}, f"arguments are not valid JSON: {exc}"
            calls.append(
                ToolCall(c.id, c.function.name, args if isinstance(args, dict) else {}, error)
            )
            wire.append(
                {
                    "id": c.id,
                    "type": "function",
                    "function": {"name": c.function.name, "arguments": c.function.arguments},
                }
            )
        entry: dict[str, Any] = {"role": "assistant", "content": message.content or ""}
        if wire:
            entry["tool_calls"] = wire
        self.messages.append(entry)
        u = response.usage
        usage = TurnUsage(
            input_tokens=getattr(u, "prompt_tokens", 0) or 0,
            output_tokens=getattr(u, "completion_tokens", 0) or 0,
        )
        return Turn(text=message.content or "", calls=calls, usage=usage, model=str(response.model))

    def add_tool_results(self, results: list[tuple[str, str, bool]]) -> None:
        for call_id, content, _ in results:
            self.messages.append({"role": "tool", "tool_call_id": call_id, "content": content})

    def add_user(self, text: str) -> None:
        self.messages.append({"role": "user", "content": text})


class TemplateProvider:
    """Offline stand-in for a model: fixed tool calls, report filled from outputs."""

    name = "template"
    model = "template"

    def start(
        self, system: str, user: str, tools: list[dict[str, Any]], alert: dict[str, Any]
    ) -> None:
        self.alert = alert
        self.state = 0
        self.results: dict[str, dict[str, Any]] = {}
        self._pending: dict[str, str] = {}

    def _call(self, name: str, args: dict[str, Any]) -> ToolCall:
        call_id = f"t{len(self._pending) + 1}"
        self._pending[call_id] = name
        return ToolCall(call_id, name, args)

    def step(self) -> Turn:
        a = self.alert
        if self.state == 0:
            self.state = 1
            calls = [
                self._call("get_user_baseline", {"user": a["user"]}),
                self._call(
                    "get_user_timeline",
                    {"user": a["user"], "start": a["day_start"], "end": a["day_end"]},
                ),
                self._call("get_graph_path", {"user": a["user"], "window": str(a["day"])}),
            ]
            return Turn(text="", calls=calls, model=self.model)
        if self.state == 1:
            self.state = 2
            return Turn(
                text="",
                calls=[self._call("search_attack", {"query": self._query()})],
                model=self.model,
            )
        return Turn(text=json.dumps(self._report()), model=self.model)

    def add_tool_results(self, results: list[tuple[str, str, bool]]) -> None:
        for call_id, content, is_error in results:
            self.results[self._pending[call_id]] = {} if is_error else json.loads(content)

    def add_user(self, text: str) -> None:
        pass  # feedback cannot change a template; the same report comes back

    # ------------------------------------------------------------ the report
    def _query(self) -> str:
        from sentinelgraph.attack.query import (
            AUTH_TYPE_PHRASES,
            LOGON_TYPE_PHRASES,
            ORIENTATION_PHRASES,
            Evidence,
            build_query,
        )

        timeline = self.results.get("get_user_timeline", {})
        path = self.results.get("get_graph_path", {})

        def known(counts: dict[str, int], phrases: dict[str, str]) -> list[str]:
            return [k for k, _ in sorted(counts.items(), key=lambda kv: -kv[1]) if k in phrases][:3]

        evidence = Evidence(
            reasons=[(r["feature"], r["direction"]) for r in self.alert["top_reasons"]],
            auth_types=known(timeline.get("by_auth_type", {}), AUTH_TYPE_PHRASES),
            logon_types=known(timeline.get("by_logon_type", {}), LOGON_TYPE_PHRASES),
            orientations=known(timeline.get("by_orientation", {}), ORIENTATION_PHRASES),
            path_hops=int(path.get("hops", 0)),
            path_hosts=int(path.get("hosts", 0)),
            success_after_failures=bool(timeline.get("success_after_3_or_more_failures")),
        )
        try:
            query = build_query(evidence)
        except ValueError:
            query = ""
        return query or "unusual authentication activity by a user account"

    def _report(self) -> dict[str, Any]:
        a = self.alert
        user, day = a["user"], a["day"]
        timeline = self.results.get("get_user_timeline", {})
        path = self.results.get("get_graph_path", {})
        hits = self.results.get("search_attack", {}).get("techniques", [])
        rows = timeline.get("rows", [])
        weak = a["signal"] == "weak"

        def row_id(r: dict[str, Any]) -> str:
            return str(r.get("event_id") or r.get("first_event_id"))

        def one_per(key: str) -> list[str]:
            seen: dict[str, str] = {}
            for r in rows:
                seen.setdefault(str(r.get(key)), row_id(r))
            return list(seen.values())[:3]

        failed = [row_id(r) for r in rows if r.get("status") == "Fail"][:3]
        any_ids = [row_id(r) for r in rows][:3]
        hop_ids = [s["first_event_id"] for s in path.get("path", []) if s["first_event_id"]]
        evidence = []
        high = [r for r in a["top_reasons"] if r["direction"] == "high"][:3]
        for r in high:
            # Cite the events that show the behaviour where the feature says which.
            feature = r["feature"]
            if "fail" in feature and failed:
                ids = failed
            elif "source" in feature:
                ids = one_per("src")
            elif "destination" in feature or "src_dst" in feature:
                ids = hop_ids[:3] or one_per("dst")
            elif "auth" in feature or "ntlm" in feature:
                ids = one_per("auth_type")
            elif "logon" in feature:
                ids = one_per("logon_type")
            else:
                ids = any_ids
            if ids:
                evidence.append({"claim": r["text"], "event_ids": ids})
        if hop_ids:
            evidence.append(
                {
                    "claim": f"get_graph_path found {path['hops']} anomalous hop(s) across "
                    f"{path['hosts']} host(s) on day {day}.",
                    "event_ids": hop_ids[:5],
                }
            )
        if timeline.get("failures") and failed:
            evidence.append(
                {
                    "claim": f"{timeline['failures']} of {timeline['events']} authentication "
                    f"events failed; the longest failure streak was "
                    f"{timeline['longest_failure_streak']}.",
                    "event_ids": failed,
                }
            )
        if not evidence and any_ids:
            evidence.append(
                {
                    "claim": f"The user had {timeline['events']} authentication events between "
                    f"{timeline['first_time']} and {timeline['last_time']}.",
                    "event_ids": any_ids,
                }
            )
        support = evidence[0]["event_ids"] if evidence else []
        techniques = []
        if not weak and support:
            techniques = [
                {
                    "technique_id": h["technique_id"],
                    "name": h["name"],
                    "rationale": "Returned by search_attack for a query built from the "
                    "alert's top reasons and event types; confirm it against the cited events.",
                    "event_ids": support,
                }
                for h in hits[:3]
            ]
        steps = [
            {
                "source": s["src"],
                "destination": s["dst"],
                "time": s["time"],
                "event_ids": [s["first_event_id"]],
            }
            for s in path.get("path", [])
            if s["first_event_id"]
        ]
        reasons = ", ".join(r["feature"] for r in high) or "none of them high"
        if weak:
            summary = (
                f"Insufficient evidence: {user} on day {day} ranks {a['rank_in_day']} in the "
                "day's alerts, but none of its behaviours is rare in the population and the "
                "graph shows no anomalous hop."
            )
        else:
            summary = (
                f"{user} on day {day} ranks {a['rank_in_day']} in the day's alerts (detector "
                f"score {a['detector_score']}). Top reasons: {reasons}."
            )
            if path.get("hops"):
                summary += (
                    f" The graph shows {path['hops']} anomalous hop(s) across "
                    f"{path['hosts']} host(s)."
                )
        rare = any(
            r["direction"] == "high"
            and r["population_tail_share"] is not None
            and r["population_tail_share"] <= 0.01
            for r in a["top_reasons"]
        )
        severity = "low" if weak else ("high" if rare and steps else "medium")
        next_steps = [f"Ask the owner of {user} whether the activity on day {day} was expected."]
        if steps:
            last = steps[-1]
            next_steps.append(
                f"Inspect {last['destination']} (reached at {last['time']}) for follow-on activity."
            )
        if failed:
            next_steps.append("Review the failed authentications for password guessing.")
        for t in techniques[:1]:
            next_steps.append(
                f"Apply the detection guidance of {t['technique_id']} ({t['name']}) to these hosts."
            )
        return {
            "summary": summary,
            "severity": severity,
            "insufficient_evidence": weak,
            "evidence": evidence,
            "techniques": techniques,
            "attack_path": steps,
            "next_steps": next_steps,
            "confidence": "low" if weak else "medium",
        }


def make_provider(cfg: AgentConfig) -> Provider:
    """The provider ``cfg.provider`` names (a fresh one per report)."""
    if cfg.provider == "template":
        return TemplateProvider()
    if cfg.provider == "anthropic":
        return AnthropicProvider(cfg)
    return OpenAICompatibleProvider(cfg)
