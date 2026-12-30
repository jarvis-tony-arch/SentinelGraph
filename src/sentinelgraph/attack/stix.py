"""Parse the ATT&CK Enterprise STIX 2 bundle into techniques.

Kept: every ``attack-pattern`` that is neither revoked nor deprecated, with
its ATT&CK ID, name (sub-techniques also carry their parent's name), tactics,
platforms, description, and detection guidance.

Since ATT&CK v18, detection guidance is no longer a field of the technique.
It sits in detection strategies (``x-mitre-detection-strategy``, linked to
the technique by a ``detects`` relationship), each made of analytics
(``x-mitre-analytic``) whose log sources point at data components
(``x-mitre-data-component``). Older bundles carried ``x_mitre_detection``
and ``x_mitre_data_sources`` on the technique itself; both are read when
present.
"""

import json
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

_CITATION = re.compile(r"\(Citation:[^)]*\)")
_LINK = re.compile(r"\[([^\]]+)\]\([^)]+\)")
_TAG = re.compile(r"</?[a-zA-Z][^>]*>")
_SPACES = re.compile(r"[ \t]+")


def clean_text(text: str) -> str:
    """Drop citations, markdown links (keep their text) and HTML tags."""
    text = _CITATION.sub("", text)
    text = _LINK.sub(r"\1", text)
    text = _TAG.sub("", text)
    lines = [_SPACES.sub(" ", line).strip() for line in text.splitlines()]
    return "\n".join(line for line in lines if line).strip()


@dataclass
class Technique:
    """One ATT&CK technique or sub-technique."""

    technique_id: str  # e.g. T1021.002
    name: str  # e.g. SMB/Windows Admin Shares
    full_name: str  # e.g. Remote Services: SMB/Windows Admin Shares
    tactics: list[str]  # display names, e.g. ["Lateral Movement"]
    platforms: list[str]
    is_subtechnique: bool
    parent_id: str | None
    url: str
    description: str
    detection: list[str] = field(default_factory=list)  # strategy names and analytics
    data_components: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _attack_ref(obj: dict[str, Any]) -> dict[str, Any] | None:
    for ref in obj.get("external_references", []):
        if ref.get("source_name") == "mitre-attack" and "external_id" in ref:
            return dict(ref)
    return None


def _current(obj: dict[str, Any]) -> bool:
    return not obj.get("revoked", False) and not obj.get("x_mitre_deprecated", False)


def _dedupe(items: list[str]) -> list[str]:
    return list(dict.fromkeys(i for i in items if i))


def parse_bundle(bundle: dict[str, Any]) -> list[Technique]:
    """Current techniques of a bundle, sorted by ATT&CK ID."""
    objects: list[dict[str, Any]] = bundle["objects"]
    by_id = {o["id"]: o for o in objects}
    tactic_names = {
        o["x_mitre_shortname"]: o["name"]
        for o in objects
        if o["type"] == "x-mitre-tactic" and _current(o)
    }
    parent_of: dict[str, str] = {}
    strategies_of: dict[str, list[str]] = {}
    for rel in objects:
        if rel["type"] != "relationship" or not _current(rel):
            continue
        if rel["relationship_type"] == "subtechnique-of":
            parent_of[rel["source_ref"]] = rel["target_ref"]
        elif rel["relationship_type"] == "detects":
            strategies_of.setdefault(rel["target_ref"], []).append(rel["source_ref"])

    techniques = []
    for obj in objects:
        if obj["type"] != "attack-pattern" or not _current(obj):
            continue
        ref = _attack_ref(obj)
        if ref is None:
            continue
        name = obj["name"]
        parent_id = None
        full_name = name
        parent = by_id.get(parent_of.get(obj["id"], ""))
        if obj.get("x_mitre_is_subtechnique") and parent is not None:
            parent_ref = _attack_ref(parent)
            parent_id = parent_ref["external_id"] if parent_ref else None
            full_name = f"{parent['name']}: {name}"
        tactics = [
            tactic_names.get(p["phase_name"], p["phase_name"].replace("-", " ").title())
            for p in obj.get("kill_chain_phases", [])
            if p.get("kill_chain_name") == "mitre-attack"
        ]

        detection: list[str] = []
        components: list[str] = list(obj.get("x_mitre_data_sources", []))
        if obj.get("x_mitre_detection"):
            detection.append(clean_text(obj["x_mitre_detection"]))
        for sid in strategies_of.get(obj["id"], []):
            strategy = by_id.get(sid)
            if strategy is None or not _current(strategy):
                continue
            detection.append(strategy["name"] + ".")
            for aid in strategy.get("x_mitre_analytic_refs", []):
                analytic = by_id.get(aid)
                if analytic is None or not _current(analytic):
                    continue
                if analytic.get("description"):
                    detection.append(clean_text(analytic["description"]))
                for source in analytic.get("x_mitre_log_source_references", []):
                    component = by_id.get(source.get("x_mitre_data_component_ref", ""))
                    if component is not None:
                        components.append(component["name"])

        techniques.append(
            Technique(
                technique_id=ref["external_id"],
                name=name,
                full_name=full_name,
                tactics=_dedupe(tactics),
                platforms=list(obj.get("x_mitre_platforms", [])),
                is_subtechnique=bool(obj.get("x_mitre_is_subtechnique", False)),
                parent_id=parent_id,
                url=ref.get("url", ""),
                description=clean_text(obj.get("description", "")),
                detection=_dedupe(detection),
                data_components=sorted(set(components)),
            )
        )
    return sorted(techniques, key=lambda t: t.technique_id)


def bundle_info(bundle: dict[str, Any]) -> dict[str, Any]:
    """What the bundle says about itself: object counts and the latest modification."""
    objects: list[dict[str, Any]] = bundle["objects"]
    collections = [o for o in objects if o["type"] == "x-mitre-collection"]
    modified = max((o.get("modified", "") for o in objects), default="")
    info: dict[str, Any] = {
        "stix_spec_version": bundle.get("spec_version"),
        "objects": len(objects),
        "latest_modified": modified,
    }
    if collections:
        info["collection_version"] = collections[0].get("x_mitre_version")
    return info


def load_bundle(path: Path) -> dict[str, Any]:
    with path.open(encoding="utf-8") as fh:
        data: dict[str, Any] = json.load(fh)
    if data.get("type") != "bundle" or "objects" not in data:
        raise ValueError(f"{path} is not a STIX bundle")
    return data
