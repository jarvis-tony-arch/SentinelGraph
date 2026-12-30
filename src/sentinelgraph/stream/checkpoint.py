"""State snapshots at day boundaries: to a file, to Redis, or nowhere.

The scorer's state lives in memory (for speed). Slots: ``warm`` holds the
state built before the first streamed day (reused by every later run with the
same settings); ``latest`` the live state of ``sentinelgraph stream`` after
each closed day, so a restarted scorer resumes from the last closed day
instead of warming up again; ``evaluate`` the same for ``stream-evaluate``,
which never resumes, so an evaluation does not move the live scorer on. A
snapshot carries a fingerprint of the settings it was built with; one that
does not match is ignored.

Pickles are only loaded from stores this deployment writes (a local folder,
its own Redis). Do not point the scorer at a store others can write to.
"""

import hashlib
import json
import os
import pickle
import time
from pathlib import Path
from typing import Any, Protocol

from sentinelgraph.config.settings import StreamConfig
from sentinelgraph.utils.logging_utils import fields, get_logger

logger = get_logger(__name__)

CHUNK_BYTES = 32 * 2**20


class Checkpointer(Protocol):
    def save(self, state: dict[str, Any], meta: dict[str, Any]) -> dict[str, Any]: ...

    def load(self, fingerprint: str) -> tuple[dict[str, Any], dict[str, Any]] | None: ...


class NoCheckpoint:
    def save(self, state: dict[str, Any], meta: dict[str, Any]) -> dict[str, Any]:
        return {}

    def load(self, fingerprint: str) -> tuple[dict[str, Any], dict[str, Any]] | None:
        return None


def _dump(state: dict[str, Any], meta: dict[str, Any]) -> tuple[bytes, dict[str, Any]]:
    started = time.perf_counter()
    blob = pickle.dumps(state, protocol=pickle.HIGHEST_PROTOCOL)
    full = {
        **meta,
        "bytes": len(blob),
        "sha256": hashlib.sha256(blob).hexdigest(),
        "saved_at": time.time(),
        "dump_seconds": round(time.perf_counter() - started, 2),
    }
    return blob, full


def _check(blob: bytes, meta: dict[str, Any]) -> dict[str, Any]:
    if hashlib.sha256(blob).hexdigest() != meta["sha256"]:
        raise ValueError("checkpoint is corrupt (SHA-256 mismatch)")
    state: dict[str, Any] = pickle.loads(blob)
    return state


SLOTS = ("warm", "latest", "evaluate")


class FileCheckpoint:
    """``<slot>.pkl`` and ``<slot>.json`` in a folder, replaced atomically."""

    def __init__(self, folder: Path, slot: str = "latest") -> None:
        self.folder = Path(folder)
        self.slot = slot

    def save(self, state: dict[str, Any], meta: dict[str, Any]) -> dict[str, Any]:
        self.folder.mkdir(parents=True, exist_ok=True)
        blob, full = _dump(state, meta)
        tmp = self.folder / f"{self.slot}.pkl.tmp"
        tmp.write_bytes(blob)
        os.replace(tmp, self.folder / f"{self.slot}.pkl")
        meta_tmp = self.folder / f"{self.slot}.json.tmp"
        meta_tmp.write_text(json.dumps(full, indent=2) + "\n")
        os.replace(meta_tmp, self.folder / f"{self.slot}.json")
        logger.info("checkpoint_saved", extra=fields(store="file", day=meta.get("day")))
        return full

    def load(self, fingerprint: str) -> tuple[dict[str, Any], dict[str, Any]] | None:
        meta_path = self.folder / f"{self.slot}.json"
        if not meta_path.is_file():
            return None
        meta = json.loads(meta_path.read_text())
        if meta.get("fingerprint") != fingerprint:
            logger.info("checkpoint_ignored", extra=fields(reason="settings differ"))
            return None
        return _check((self.folder / f"{self.slot}.pkl").read_bytes(), meta), meta


class RedisCheckpoint:
    """The pickle in 32 MB chunks under ``<prefix>:<i>``, then ``<prefix>:meta``."""

    def __init__(self, url: str, prefix: str, client: Any = None) -> None:
        if client is None:
            try:
                import redis
            except ImportError as exc:  # pragma: no cover - depends on the extra
                raise RuntimeError(
                    "Redis checkpoints need the optional stream extra: "
                    "pip install -r requirements-stream.lock (or make setup-stream)"
                ) from exc
            client = redis.Redis.from_url(url)
        self.client = client
        self.prefix = prefix

    def save(self, state: dict[str, Any], meta: dict[str, Any]) -> dict[str, Any]:
        blob, full = _dump(state, meta)
        chunks = [blob[i : i + CHUNK_BYTES] for i in range(0, len(blob), CHUNK_BYTES)] or [b""]
        full["chunks"] = len(chunks)
        pipe = self.client.pipeline()
        for i, chunk in enumerate(chunks):
            pipe.set(f"{self.prefix}:{i}", chunk)
        pipe.set(f"{self.prefix}:meta", json.dumps(full))
        pipe.execute()
        logger.info("checkpoint_saved", extra=fields(store="redis", day=meta.get("day")))
        return full

    def load(self, fingerprint: str) -> tuple[dict[str, Any], dict[str, Any]] | None:
        raw = self.client.get(f"{self.prefix}:meta")
        if raw is None:
            return None
        meta = json.loads(raw)
        if meta.get("fingerprint") != fingerprint:
            logger.info("checkpoint_ignored", extra=fields(reason="settings differ"))
            return None
        parts = [self.client.get(f"{self.prefix}:{i}") for i in range(meta["chunks"])]
        if any(p is None for p in parts):
            raise ValueError("checkpoint is incomplete in Redis")
        return _check(b"".join(parts), meta), meta


def make_checkpointer(cfg: StreamConfig, slot: str = "latest") -> Checkpointer:
    if slot not in SLOTS:
        raise ValueError(f"unknown checkpoint slot {slot!r}; expected one of {SLOTS}")
    if cfg.checkpoint == "file":
        return FileCheckpoint(cfg.checkpoint_dir, slot)
    if cfg.checkpoint == "redis":
        return RedisCheckpoint(cfg.redis_url, f"{cfg.redis_prefix}:{slot}")
    return NoCheckpoint()
