"""Phase 9: investigation agent, post-check, providers and evaluation."""

import csv
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pandas as pd
import pytest
from typer.testing import CliRunner

from sentinelgraph.agent.evaluate import (
    alert_for,
    build_context,
    file_stem,
    render_labels,
    run_agent_evaluation,
    score_labels,
    split_alerts,
    write_label_sheet,
)
from sentinelgraph.agent.loop import estimate_cost, investigate, parse_draft
from sentinelgraph.agent.providers import (
    AnthropicProvider,
    OpenAICompatibleProvider,
    ProviderError,
    TemplateProvider,
    ToolCall,
    Turn,
    TurnUsage,
    make_provider,
)
from sentinelgraph.agent.schema import ReportDraft, render_markdown
from sentinelgraph.agent.text import number_matches, numbers_in, numbers_with_precision
from sentinelgraph.agent.tools import Session, parse_window, tool_specs, with_event_ids
from sentinelgraph.agent.validate import check_report
from sentinelgraph.attack.corpus import ingest_attack
from sentinelgraph.cli import SYNTHETIC_SPLITS, app
from sentinelgraph.config.settings import (
    SYNTHETIC_AUTH_FILE,
    SYNTHETIC_REDTEAM_FILE,
    AgentConfig,
    load_settings,
)
from sentinelgraph.ingest.chunked import ingest_auth, ingest_redteam

FIXTURE = Path(__file__).parent / "fixtures" / "attack_mini.json"
runner = CliRunner()


# ------------------------------------------------------------------ fixtures
@pytest.fixture(scope="module")
def world(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Any]:
    """The synthetic data ingested, the STIX fixture indexed, and a context."""
    tmp = tmp_path_factory.mktemp("agent")
    settings = load_settings()
    settings.evaluation.splits = dict(SYNTHETIC_SPLITS)
    settings.paths.results_dir = tmp / "results"
    source = tmp / "parquet"
    ingest_auth(SYNTHETIC_AUTH_FILE, source, settings.ingest, settings.accounts)
    ingest_redteam(SYNTHETIC_REDTEAM_FILE, source, settings.accounts)
    attack = tmp / "attack"
    ingest_attack(settings.attack, attack, source=FIXTURE)
    dirs = {
        "parquet": source,
        "features": tmp / "features",
        "graph": tmp / "graph",
        "attack": attack,
    }
    ctx, features, explainer = build_context(
        settings, dirs["parquet"], dirs["features"], dirs["graph"], dirs["attack"]
    )
    alerts = split_alerts(settings, features, explainer, "test")
    return {
        "tmp": tmp,
        "settings": settings,
        "dirs": dirs,
        "ctx": ctx,
        "alerts": alerts,
        "features": features,
        "explainer": explainer,
    }


def _strong(world: dict[str, Any]) -> Any:
    ctx = world["ctx"]
    return next(a for a in world["alerts"] if ctx.signal(a)[0] == "clear")


def _template_report(world: dict[str, Any], alert: Any) -> tuple[ReportDraft, Session, str]:
    """Run the template's tool calls by hand and return its draft with the session."""
    ctx = world["ctx"]
    signal, basis = ctx.signal(alert)
    payload = alert.payload(signal, basis)
    session = Session()
    session.record(payload)
    t = TemplateProvider()
    t.start("", "", tool_specs(), payload)
    while True:
        turn = t.step()
        if not turn.calls:
            return parse_draft(turn.text), session, signal
        t.add_tool_results(
            [(c.id, *ctx.run_tool(c.name, c.args, alert, session)) for c in turn.calls]
        )


# --------------------------------------------------------------------- text
def test_numbers_skip_identifiers_and_keep_precision():
    text = (
        "U12@DOM1 reached C1234 via E15-0a1b2c3d at 03:12:44 on day 15; 12.5 times its "
        "median, 45% failed, 1,234 events, T1078.003 and d15."
    )
    found = numbers_with_precision(text)
    assert (15.0, 0, False) in found
    assert (12.5, 1, False) in found
    assert (45.0, 0, True) in found
    assert (1234.0, 0, False) in found
    values = [v for v, _, _ in found]
    assert values.count(1234.0) == 1  # "1,234", not "C1234"
    assert not {1078.0, 3.0, 44.0, 12.0, 1.0} & set(values)  # IDs, hex and clock parts
    assert numbers_in("3,4 and 50%") >= {3.0, 4.0, 50.0, 0.5}


def test_number_matching_is_to_the_written_precision():
    assert number_matches(12.5, 1, False, [12.47])
    assert not number_matches(12.6, 1, False, [12.47])
    assert number_matches(12, 0, False, [12.47])
    assert number_matches(45, 0, True, [0.453])
    assert not number_matches(45, 0, False, [0.453])


def test_parse_window_and_draft():
    assert parse_window("15") == (15, 15)
    assert parse_window("d14-d15") == (14, 15)
    with pytest.raises(ValueError):
        parse_window("15-14")
    with pytest.raises(ValueError):
        parse_window("yesterday")
    with pytest.raises(ValueError, match="no JSON"):
        parse_draft("I could not decide.")
    with pytest.raises(ValueError, match="schema"):
        parse_draft('```json\n{"summary": "x"}\n```')


def test_event_ids_are_stable_and_order_independent():
    events = pd.DataFrame(
        {
            "timestamp": [5, 1, 5],
            "source_computer": ["C2", "C1", "C1"],
            "destination_computer": ["C3", "C3", "C3"],
            "destination_user": ["U1@DOM1"] * 3,
            "authentication_type": ["NTLM"] * 3,
            "logon_type": ["Network"] * 3,
            "authentication_orientation": ["LogOn"] * 3,
            "status": ["Success"] * 3,
        }
    )
    a = with_event_ids(events, "U1@DOM1", 4)
    b = with_event_ids(events.iloc[::-1], "U1@DOM1", 4)
    assert list(a["event_id"]) == list(b["event_id"])
    assert list(a["source_computer"]) == ["C1", "C1", "C2"]
    assert all(e.startswith("E4-") and len(e) == 11 for e in a["event_id"])
    assert len(set(a["event_id"])) == 3


# --------------------------------------------------------------- the tools
def test_tool_specs_are_strict_objects():
    specs = tool_specs()
    assert [s["name"] for s in specs] == [
        "get_user_timeline",
        "get_user_baseline",
        "get_graph_path",
        "search_attack",
    ]
    for s in specs:
        assert s["parameters"]["additionalProperties"] is False
        assert set(s["parameters"]["required"]) == set(s["parameters"]["properties"])


def test_tools_never_look_past_the_alert_day(world):
    ctx, alert = world["ctx"], _strong(world)
    session = Session()
    later = (alert.day + 5) * 86_400
    old = ctx.cfg.timeline_max_days
    ctx.cfg.timeline_max_days = 1
    try:
        out, err = ctx.run_tool(
            "get_user_timeline", {"user": alert.user, "start": 0, "end": later}, alert, session
        )
    finally:
        ctx.cfg.timeline_max_days = old
    data = json.loads(out)
    assert not err
    assert data["end"] == (alert.day + 1) * 86_400
    assert "clipped" in data["note"] and "at most" in data["note"]
    assert data["start"] == alert.day * 86_400
    out, _ = ctx.run_tool(
        "get_graph_path",
        {"user": alert.user, "window": f"{alert.day}-{alert.day + 3}"},
        alert,
        session,
    )
    assert json.loads(out)["window"] == f"{alert.day}-{alert.day}"
    out, _ = ctx.run_tool("get_user_baseline", {"user": alert.user}, alert, session)
    base = json.loads(out)
    assert base["baseline_days"].endswith(str(alert.day - 1))
    assert {f["feature"] for f in base["features"]} >= {"total_events", "failed_events"}


def test_tool_errors_are_returned_not_raised(world):
    ctx, alert = world["ctx"], world["alerts"][0]
    session = Session()
    for name, args, needle in [
        ("get_user_timeline", {"user": alert.user}, "invalid arguments"),
        ("get_user_timeline", {"user": alert.user, "start": 10**9, "end": 10**9 + 1}, "end must"),
        ("get_graph_path", {"user": alert.user, "window": "soon"}, "window"),
        ("delete_everything", {}, "unknown tool"),
    ]:
        out, err = ctx.run_tool(name, args, alert, session)
        assert err and needle in json.loads(out)["error"]


def test_busy_days_are_grouped(world):
    ctx, alert = world["ctx"], _strong(world)
    old = ctx.cfg.timeline_limit
    ctx.cfg.timeline_limit = 5
    try:
        out, _ = ctx.run_tool(
            "get_user_timeline",
            {"user": alert.user, "start": alert.day * 86_400, "end": (alert.day + 1) * 86_400},
            alert,
            Session(),
        )
    finally:
        ctx.cfg.timeline_limit = old
    data = json.loads(out)
    assert data["grouped"] and len(data["rows"]) == 5
    assert data["groups_omitted"] == data["groups"] - 5
    assert {"first_event_id", "last_event_id", "count"} <= set(data["rows"][0])


# ------------------------------------------------------------- post-check
def test_template_draft_passes_the_post_check(world):
    draft, session, signal = _template_report(world, _strong(world))
    check = check_report(draft, session, signal)
    assert check.passed, check.errors
    assert check.event_ids_cited == check.event_ids_valid > 0
    assert check.numbers_checked == check.numbers_matched > 0


def test_post_check_catches_fabrication(world):
    draft, session, signal = _template_report(world, _strong(world))
    bad = draft.model_copy(deep=True)
    bad.evidence[0].event_ids = ["E99-deadbeef"]
    bad.summary += " It made 987654 logons at 23:59."
    bad.techniques[0].technique_id = "T9999"
    bad.next_steps.append("Check T1003 too.")
    bad.attack_path.append(
        bad.attack_path[0].model_copy(update={"source": "C0", "destination": "C1"})
    )
    bad.evidence.append(bad.evidence[0].model_copy(update={"event_ids": []}))
    check = check_report(bad, session, signal)
    text = "\n".join(check.errors)
    assert not check.passed
    assert "E99-deadbeef" in text
    assert "987654" in text and "23:59" in text
    assert "T9999" in text and "T1003" in text
    assert "not a returned hop" in text
    assert "cites no event ID" in text
    assert check.event_ids_valid < check.event_ids_cited


def test_weak_signal_must_say_insufficient_evidence(world):
    ctx = world["ctx"]
    weak = next(a for a in world["alerts"] if ctx.signal(a)[0] == "weak")
    draft, session, signal = _template_report(world, weak)
    assert signal == "weak" and draft.insufficient_evidence and draft.severity == "low"
    assert check_report(draft, session, signal).passed
    loud = draft.model_copy(update={"insufficient_evidence": False, "summary": "Breach."})
    assert any("weak" in e for e in check_report(loud, session, signal).errors)
    quiet = draft.model_copy(update={"summary": "Nothing to see."})
    assert any("does not say so" in e for e in check_report(quiet, session, "clear").errors)


# ---------------------------------------------------------------- the loop
class Scripted:
    """A fake model: tool calls first, then the replies given, one per attempt."""

    name, model = "scripted", "claude-opus-5-6"

    def __init__(self, replies: list[Any]) -> None:
        self.replies, self.feedback = list(replies), []

    def start(self, system, user, tools, alert):
        self.alert, self.called = alert, False
        self.template = TemplateProvider()
        self.template.start(system, user, tools, alert)

    def step(self) -> Turn:
        usage = TurnUsage(input_tokens=1000, output_tokens=100, cache_read_tokens=500)
        turn = self.template.step()
        if turn.calls:
            return Turn("", turn.calls, usage, self.model)
        reply = self.replies.pop(0) if len(self.replies) > 1 else self.replies[0]
        good = json.loads(turn.text)
        return Turn(reply(good) if callable(reply) else reply, [], usage, self.model)

    def add_tool_results(self, results):
        self.template.add_tool_results(results)

    def add_user(self, text):
        self.feedback.append(text)


def _fake_id(good: dict) -> str:
    bad = json.loads(json.dumps(good))
    bad["evidence"][0]["event_ids"] = ["E1-00000000"]
    return json.dumps(bad)


def test_failed_check_is_regenerated(world):
    alert = _strong(world)
    model = Scripted([_fake_id, json.dumps])
    report = investigate(world["ctx"], alert, model)
    assert report.status == "validated" and report.attempts == 2
    assert report.first_check is not None and not report.first_check.passed
    assert "E1-00000000" in model.feedback[0]
    assert report.usage.llm_calls >= 4 and report.usage.tool_calls == 4
    # 2 attempts x (3 model calls + 1 reply): priced at the configured Opus rate.
    assert report.cost_usd is not None and report.cost_usd > 0


def test_report_still_failing_is_flagged(world):
    alert = _strong(world)
    report = investigate(world["ctx"], alert, Scripted([_fake_id]))
    assert report.status == "flagged" and report.attempts == world["settings"].agent.max_attempts
    assert report.check is not None and report.check.errors
    assert "Post-check problems" in render_markdown(report)


def test_unparsable_reply_fails(world):
    alert = _strong(world)
    report = investigate(world["ctx"], alert, Scripted(["no idea"]))
    assert report.status == "failed" and report.report is None
    assert "no JSON" in (report.error or "")
    assert "No report" in render_markdown(report)


def test_provider_error_is_reported(world):
    class Broken(Scripted):
        def step(self):
            raise ProviderError("the model refused (category cyber)")

    report = investigate(world["ctx"], world["alerts"][0], Broken(["x"]))
    assert report.status == "failed" and "refused" in (report.error or "")


def test_cost_estimate():
    cfg = AgentConfig()
    turn = Turn("", [], TurnUsage(1_000_000, 100_000, 1_000_000, 1_000_000), "claude-opus-5-6")
    # 1M in x $4 + 0.1M out x $20 + 1M cache write x $5 + 1M cache read x $0.4
    assert estimate_cost(cfg, "anthropic", [turn]) == pytest.approx(4 + 2 + 5 + 0.4)
    dated = Turn("", [], TurnUsage(1_000_000), "claude-opus-5-6-preview")
    assert estimate_cost(cfg, "anthropic", [dated]) == pytest.approx(4)
    assert estimate_cost(cfg, "openai", [Turn("", [], TurnUsage(10), "gpt-x")]) is None
    assert estimate_cost(cfg, "template", []) == 0.0
    assert estimate_cost(cfg, "ollama", [Turn("", [], TurnUsage(10), "llama")]) == 0.0


# ----------------------------------------------------------- the providers
def _block(**kw):
    return SimpleNamespace(**kw)


class FakeAnthropic:
    def __init__(self, responses):
        self.responses, self.calls = list(responses), []
        self.messages = SimpleNamespace(create=self._create)
        self.beta = SimpleNamespace(messages=SimpleNamespace(create=self._create))

    def _create(self, **kwargs):
        self.calls.append(kwargs)
        return self.responses.pop(0)


def _anthropic_reply(stop, content, model="claude-opus-5-6"):
    usage = SimpleNamespace(
        input_tokens=10, output_tokens=5, cache_read_input_tokens=3, cache_creation_input_tokens=2
    )
    return SimpleNamespace(stop_reason=stop, content=content, usage=usage, model=model)


def test_anthropic_provider_round_trip():
    tool = _block(type="tool_use", id="tu1", name="get_user_baseline", input={"user": "U1"})
    client = FakeAnthropic(
        [
            _anthropic_reply("schema_enforcement_failed", []),
            _anthropic_reply("tool_use", [_block(type="thinking", thinking=""), tool]),
            _anthropic_reply("end_turn", [_block(type="text", text="{}")], "claude-opus-4-8"),
        ]
    )
    p = AnthropicProvider(AgentConfig(provider="anthropic"), client=client)
    p.start("system", "user", tool_specs(), {})
    turn = p.step()
    assert [c.name for c in turn.calls] == ["get_user_baseline"]
    assert turn.usage.cache_read_tokens == 3 and turn.model == "claude-opus-5-6"
    assert len(client.calls) == 2  # the schema_enforcement_failed reply was retried
    sent = client.calls[0]
    assert sent["model"] == "claude-opus-5-6" and sent["output_config"] == {"effort": "medium"}
    assert sent["fallbacks"] == "default" and sent["betas"]
    assert all(t["strict"] for t in sent["tools"]) and "thinking" not in sent
    p.add_tool_results([("tu1", "{}", False)])
    assert p.messages[-1]["content"][0]["tool_use_id"] == "tu1"
    final = p.step()
    assert final.text == "{}" and not final.calls and final.model == "claude-opus-4-8"
    assert p.messages[1]["content"][0].type == "thinking"  # blocks kept unchanged
    p.add_user("again")
    assert p.messages[-1] == {"role": "user", "content": "again"}


def test_anthropic_provider_stops():
    for stop, needle in [("refusal", "refused"), ("max_tokens", "max_tokens")]:
        reply = _anthropic_reply(stop, [])
        reply.stop_details = SimpleNamespace(category="cyber")
        cfg = AgentConfig(provider="anthropic", anthropic_fallbacks=False)
        p = AnthropicProvider(cfg, client=FakeAnthropic([reply]))
        p.start("s", "u", tool_specs(), {})
        with pytest.raises(ProviderError, match=needle):
            p.step()


class FakeOpenAI:
    def __init__(self, responses):
        self.responses, self.calls = list(responses), []
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    def _create(self, **kwargs):
        self.calls.append(kwargs)
        return self.responses.pop(0)


def _openai_reply(content, calls=(), finish="stop"):
    message = SimpleNamespace(content=content, tool_calls=list(calls) or None)
    return SimpleNamespace(
        choices=[SimpleNamespace(message=message, finish_reason=finish)],
        usage=SimpleNamespace(prompt_tokens=7, completion_tokens=3),
        model="m1",
    )


def test_openai_compatible_provider():
    call = SimpleNamespace(
        id="c1", function=SimpleNamespace(name="search_attack", arguments='{"query": "x"}')
    )
    broken = SimpleNamespace(id="c2", function=SimpleNamespace(name="search_attack", arguments="{"))
    client = FakeOpenAI([_openai_reply(None, [call, broken]), _openai_reply("{}")])
    p = OpenAICompatibleProvider(AgentConfig(provider="ollama", model="llama3.1"), client=client)
    p.start("s", "u", tool_specs(), {})
    turn = p.step()
    assert turn.calls[0].args == {"query": "x"} and turn.calls[1].error
    assert "max_tokens" in client.calls[0] and client.calls[0]["tools"][0]["type"] == "function"
    p.add_tool_results([("c1", "{}", False), ("c2", "{}", True)])
    assert [m["role"] for m in p.messages[-2:]] == ["tool", "tool"]
    assert p.step().text == "{}"
    cut = OpenAICompatibleProvider(
        AgentConfig(provider="openai", model="m"),
        client=FakeOpenAI([_openai_reply("", finish="length")]),
    )
    cut.start("s", "u", [], {})
    with pytest.raises(ProviderError, match="length"):
        cut.step()
    assert "max_completion_tokens" in cut.client.calls[0]


def test_make_provider_needs_a_model_for_openai():
    assert isinstance(make_provider(AgentConfig()), TemplateProvider)
    with pytest.raises(ValueError, match=r"agent\.model is required"):
        make_provider(AgentConfig(provider="openai"))
    assert ToolCall("a", "b", {}).error is None


@pytest.mark.skipif(
    importlib.util.find_spec("anthropic") is None or importlib.util.find_spec("openai") is None,
    reason="agent extra not installed",
)
def test_real_sdk_clients_construct_without_a_network(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key")
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    assert AnthropicProvider(AgentConfig(provider="anthropic")).model == "claude-opus-5-6"
    p = OpenAICompatibleProvider(AgentConfig(provider="ollama", model="llama3.1"))
    assert "11434" in str(p.client.base_url)


# -------------------------------------------------------------- evaluation
def test_evaluation_on_synthetic(world):
    d, settings = world["dirs"], world["settings"]
    out = world["tmp"] / "eval"
    sheet = world["tmp"] / "labels" / "reports_to_label.csv"
    sheet.parent.mkdir()
    paths, results = run_agent_evaluation(
        settings,
        d["parquet"],
        d["features"],
        d["graph"],
        d["attack"],
        out,
        limit=12,
        label_file=sheet,
    )
    s = results["summary"]
    assert s["reports"] == 12 and s["status"]["validated"] == 12
    assert s["final"]["event_citations"]["rate"] == 1.0
    assert s["final"]["numbers"]["rate"] == 1.0
    assert s["weak_signal_alerts"] == s["weak_reported_insufficient"]
    assert results["run"]["search_mode"] == "bm25"
    assert "not a language model" in paths["markdown"].read_text(encoding="utf-8")
    assert len(list((out / "reports").glob("*.md"))) == 12
    rows = list(csv.DictReader(sheet.open(encoding="utf-8")))
    assert len(rows) == min(settings.agent.label_sample, 12)
    assert all(r[c] == "" for r in rows for c in ("technique_correct", "faithful", "actionable"))
    assert all(
        (sheet.parent / "reports_to_label" / Path(r["report_file"]).name).is_file() for r in rows
    )
    # A sheet with labels in it is never overwritten.
    rows[0]["faithful"] = "y"
    with sheet.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    with pytest.raises(FileExistsError):
        write_label_sheet([], 3, 0, sheet)


def test_report_file_names_are_portable():
    assert file_stem("test-d2-U1@DOM1") == "test-d2-U1@DOM1"
    odd = file_stem("test-d19-U8195@?")
    assert odd.startswith("test-d19-U8195@_-") and "?" not in odd
    assert odd != file_stem("test-d19-U8195@*")


def test_score_labels(tmp_path):
    sheet = tmp_path / "s.csv"
    sheet.write_text(
        "report_id,technique_correct,faithful,actionable,notes\na,y,Y,n,\nb,n,yes,maybe,\nc,,y,,\n",
        encoding="utf-8",
    )
    scores = score_labels(sheet)
    tc, fa, ac = (scores["columns"][c] for c in ("technique_correct", "faithful", "actionable"))
    assert (tc["labelled"], tc["yes"], tc["rate"], tc["unlabelled"]) == (2, 1, 0.5, 1)
    assert fa["rate"] == 1.0 and fa["ci95"][1] == pytest.approx(1.0) and fa["ci95"][0] < 1
    assert ac["invalid_values"] == ["maybe"] and ac["labelled"] == 1
    assert "maybe" in render_labels(scores)


def test_alert_for_any_user_day(world):
    a = world["alerts"][0]
    again = alert_for(world["settings"], world["features"], world["explainer"], a.user, a.day)
    assert again.rank == a.rank and again.split == "test"
    with pytest.raises(ValueError):
        alert_for(world["settings"], world["features"], world["explainer"], "nobody", a.day)


def test_cli_investigate_and_evaluate(tmp_path):
    result = runner.invoke(app, ["investigate", "--synthetic", "--user", "U180@DOM1", "--day", "2"])
    assert result.exit_code == 0, result.output
    assert "# Incident report test-d2-U180@DOM1" in result.output
    as_json = runner.invoke(
        app, ["investigate", "--synthetic", "--user", "U180@DOM1", "--day", "2", "--json"]
    )
    assert json.loads(as_json.output[as_json.output.index("{") :])["status"] == "validated"
    out = tmp_path / "agent"
    result = runner.invoke(
        app, ["agent-evaluate", "--synthetic", "--limit", "3", "--output-dir", str(out)]
    )
    assert result.exit_code == 0, result.output
    assert (out / "reports_to_label.csv").is_file() and (out / "agent_eval.json").is_file()
    result = runner.invoke(
        app,
        [
            "agent-score-labels",
            "--labels",
            str(out / "reports_to_label.csv"),
            "--output-dir",
            str(out),
        ],
    )
    assert result.exit_code == 0 and (out / "human_labels.json").is_file()
    missing = runner.invoke(app, ["agent-score-labels", "--labels", str(tmp_path / "none.csv")])
    assert missing.exit_code == 1
    no_model = runner.invoke(
        app, ["investigate", "--synthetic", "--user", "U1", "--day", "2", "--provider", "openai"]
    )
    assert no_model.exit_code == 1 and "agent.model is required" in no_model.output
