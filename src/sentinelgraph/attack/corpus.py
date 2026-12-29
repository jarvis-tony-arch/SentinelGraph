"""Download the ATT&CK bundle, chunk it by technique, and write the corpus.

Chunks never cross a technique: each technique gives an overview section
(its description) and a detection section (detection strategies, analytics
and data components), each split into overlapping word windows. Every chunk
starts with the technique's ID, name, tactics and platforms, so a window
from the middle of a long description still says what it is about.

Outputs, in ``paths.attack_dir``:

* ``raw/enterprise-attack-<version>.json``: the bundle as downloaded.
* ``techniques.json`` and ``chunks.json``: the parsed corpus.
* ``manifest.json``: ATT&CK version, source URL, SHA-256 of the bundle,
  counts, chunking settings and a hash of the chunks (the dense index is
  cached under that hash).
"""

import hashlib
import json
import shutil
import urllib.request
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from sentinelgraph.attack.stix import Technique, bundle_info, load_bundle, parse_bundle
from sentinelgraph.config.settings import AttackConfig
from sentinelgraph.utils.logging_utils import fields, get_logger

log = get_logger(__name__)


@dataclass
class Chunk:
    """A window of one technique's text."""

    chunk_id: str  # e.g. T1021.002#overview-0
    technique_id: str
    section: str  # "overview" or "detection"
    text: str


def technique_header(t: Technique) -> str:
    tactics = ", ".join(t.tactics) or "none"
    platforms = ", ".join(t.platforms) or "none"
    return f"{t.technique_id} {t.full_name}. Tactics: {tactics}. Platforms: {platforms}."


def _windows(words: list[str], size: int, overlap: int) -> list[list[str]]:
    if len(words) <= size:
        return [words]
    step = size - overlap
    out = []
    for start in range(0, len(words), step):
        out.append(words[start : start + size])
        if start + size >= len(words):
            break
    return out


def build_chunks(techniques: list[Technique], words: int, overlap: int) -> list[Chunk]:
    chunks = []
    for t in techniques:
        header = technique_header(t)
        sections = {"overview": t.description}
        detection = " ".join(t.detection)
        if t.data_components:
            detection += " Data components: " + ", ".join(t.data_components) + "."
        if detection.strip():
            sections["detection"] = "Detection: " + detection.strip()
        for section, body in sections.items():
            body_words = body.split()
            if not body_words:
                chunks.append(
                    Chunk(f"{t.technique_id}#{section}-0", t.technique_id, section, header)
                )
                continue
            for i, window in enumerate(_windows(body_words, words, overlap)):
                text = f"{header} {' '.join(window)}"
                chunks.append(
                    Chunk(f"{t.technique_id}#{section}-{i}", t.technique_id, section, text)
                )
    return chunks


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def corpus_hash(chunks: list[Chunk]) -> str:
    payload = json.dumps([asdict(c) for c in chunks], sort_keys=True).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def bundle_path(cfg: AttackConfig, attack_dir: Path) -> Path:
    return attack_dir / "raw" / f"enterprise-attack-{cfg.version}.json"


def download_bundle(cfg: AttackConfig, dest: Path, timeout: float = 600) -> Path:
    """Fetch the bundle of ``cfg.version`` from mitre/cti (skipped if already there)."""
    if dest.exists():
        return dest
    url = cfg.url.format(version=cfg.version)
    dest.parent.mkdir(parents=True, exist_ok=True)
    partial = dest.with_suffix(".part")
    log.info("attack_download", extra=fields(url=url))
    with urllib.request.urlopen(url, timeout=timeout) as response, partial.open("wb") as out:
        shutil.copyfileobj(response, out, length=1 << 20)
    partial.replace(dest)
    return dest


def ingest_attack(
    cfg: AttackConfig, attack_dir: Path, source: Path | None = None
) -> dict[str, Any]:
    """Parse the bundle (``source``, or the downloaded release) and write the corpus."""
    path = source if source is not None else download_bundle(cfg, bundle_path(cfg, attack_dir))
    digest = sha256_file(path)
    if source is None and cfg.sha256 and digest != cfg.sha256:
        raise ValueError(
            f"{path} has SHA-256 {digest}, expected {cfg.sha256} for ATT&CK v{cfg.version}. "
            "Delete it to download again, or update attack.sha256 if you changed the version."
        )
    bundle = load_bundle(path)
    techniques = parse_bundle(bundle)
    if not techniques:
        raise ValueError(f"{path} holds no current ATT&CK techniques")
    chunks = build_chunks(techniques, cfg.chunk_words, cfg.chunk_overlap)
    attack_dir.mkdir(parents=True, exist_ok=True)
    (attack_dir / "techniques.json").write_text(
        json.dumps([t.to_dict() for t in techniques], indent=1), encoding="utf-8"
    )
    (attack_dir / "chunks.json").write_text(
        json.dumps([asdict(c) for c in chunks], indent=1), encoding="utf-8"
    )
    manifest = {
        "attack_version": cfg.version if source is None else None,
        "source": cfg.url.format(version=cfg.version) if source is None else path.name,
        "bundle_sha256": digest,
        "bundle": bundle_info(bundle),
        "techniques": len(techniques),
        "subtechniques": sum(t.is_subtechnique for t in techniques),
        "with_detection": sum(bool(t.detection) for t in techniques),
        "chunks": len(chunks),
        "chunk_words": cfg.chunk_words,
        "chunk_overlap": cfg.chunk_overlap,
        "corpus_hash": corpus_hash(chunks),
    }
    (attack_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    log.info(
        "attack_ingested",
        extra=fields(techniques=len(techniques), chunks=len(chunks), version=cfg.version),
    )
    return manifest


@dataclass
class Corpus:
    techniques: dict[str, Technique]
    chunks: list[Chunk]
    manifest: dict[str, Any]


def load_corpus(attack_dir: Path) -> Corpus:
    manifest_file = attack_dir / "manifest.json"
    if not manifest_file.exists():
        raise FileNotFoundError(
            f"No ATT&CK corpus in {attack_dir}. Run `sentinelgraph attack-ingest` first."
        )
    manifest = json.loads(manifest_file.read_text(encoding="utf-8"))
    techniques = [
        Technique(**t) for t in json.loads((attack_dir / "techniques.json").read_text("utf-8"))
    ]
    chunks = [Chunk(**c) for c in json.loads((attack_dir / "chunks.json").read_text("utf-8"))]
    return Corpus({t.technique_id: t for t in techniques}, chunks, manifest)
