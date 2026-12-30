"""The post-check: is every statement in a report backed by a tool output?

Checks, each failure an error message the model gets back when the report is
regenerated:

* every evidence item, technique and path step cites at least one event ID,
  and every event ID cited (in a list or in the text) was returned by a tool;
* every ATT&CK technique cited was returned by ``search_attack``;
* every path step is a hop that ``get_graph_path`` returned;
* every number in the text matches a number in the tool outputs or the alert,
  to the precision it is written with (``12.5`` matches ``12.47``; ``45%``
  matches ``0.453``); every clock time matches one the tools gave;
* a weak-signal alert is reported as insufficient evidence, and a report that
  says insufficient evidence says so in its summary.

Numbers are taken from free text only after removing identifiers (any word
containing a letter, such as ``C1234``, ``U12@DOM1``, ``T1078.003``, ``d15``
or an event ID) and clock times, which are checked on their own. Small whole
numbers (0, 1, 2, ...) almost always appear somewhere in the tool outputs, so
the numeric check is strict for measured values and lenient for counts below
about 10.
"""

from sentinelgraph.agent.schema import INSUFFICIENT, CheckResult, ReportDraft
from sentinelgraph.agent.text import (
    CLOCK,
    EVENT_ID,
    TECHNIQUE_ID,
    number_matches,
    numbers_with_precision,
)
from sentinelgraph.agent.tools import Session


def _texts(d: ReportDraft) -> list[tuple[str, str]]:
    out = [("summary", d.summary)]
    out += [(f"evidence {i}", e.claim) for i, e in enumerate(d.evidence, start=1)]
    out += [(f"technique {t.technique_id}", t.rationale) for t in d.techniques]
    out += [(f"next step {i}", s) for i, s in enumerate(d.next_steps, start=1)]
    return out


def check_report(d: ReportDraft, session: Session, signal: str) -> CheckResult:
    """Post-check a draft against what the tools returned in ``session``."""
    errors: list[str] = []
    cited: set[str] = set()
    for i, e in enumerate(d.evidence, start=1):
        if not e.event_ids:
            errors.append(f"evidence {i} cites no event ID")
        cited.update(e.event_ids)
    for t in d.techniques:
        if not t.event_ids:
            errors.append(f"technique {t.technique_id} cites no event ID")
        cited.update(t.event_ids)
    for i, s in enumerate(d.attack_path, start=1):
        if not s.event_ids:
            errors.append(f"path step {i} cites no event ID")
        cited.update(s.event_ids)
        if session.hops and (s.source, s.destination) not in session.hops:
            errors.append(f"path step {i} ({s.source} → {s.destination}) is not a returned hop")
        elif not session.hops:
            errors.append(f"path step {i}: get_graph_path returned no hops")
        for c in CLOCK.findall(s.time):
            if c not in session.clocks:
                errors.append(f"path step {i}: time {c} was not in any tool output")
    texts = _texts(d)
    for _, text in texts:
        cited.update(EVENT_ID.findall(text))
    bad_ids = sorted(cited - session.event_ids)
    if bad_ids:
        errors.append(f"event IDs not returned by any tool: {', '.join(bad_ids[:10])}")

    techniques = {t.technique_id for t in d.techniques}
    for _, text in texts:
        techniques.update(TECHNIQUE_ID.findall(text))
    bad_tech = sorted(techniques - set(session.techniques))
    if bad_tech:
        errors.append(f"techniques not returned by search_attack: {', '.join(bad_tech)}")

    checked = matched = 0
    for where, text in texts:
        for c in CLOCK.findall(EVENT_ID.sub(" ", text)):
            checked += 1
            if c in session.clocks:
                matched += 1
            else:
                errors.append(f"{where}: time {c} was not in any tool output")
        for value, decimals, percent in numbers_with_precision(text):
            checked += 1
            if number_matches(value, decimals, percent, session.numbers):
                matched += 1
            else:
                shown = f"{value:g}{'%' if percent else ''}"
                errors.append(f"{where}: the number {shown} does not match any tool output")

    says = INSUFFICIENT in d.summary.lower()
    if signal == "weak" and not (d.insufficient_evidence and says):
        errors.append(
            "the alert's signal is weak: set insufficient_evidence to true and start the "
            "summary with 'Insufficient evidence'"
        )
    if d.insufficient_evidence and not says:
        errors.append("insufficient_evidence is true but the summary does not say so")
    return CheckResult(
        passed=not errors,
        errors=errors,
        event_ids_cited=len(cited),
        event_ids_valid=len(cited & session.event_ids),
        techniques_cited=len(techniques),
        techniques_valid=len(techniques & set(session.techniques)),
        numbers_checked=checked,
        numbers_matched=matched,
    )
