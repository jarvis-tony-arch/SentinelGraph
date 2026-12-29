"""Dense embeddings (FAISS) and the cross-encoder reranker.

Both models come from the optional ``rag`` extra (sentence-transformers on
CPU PyTorch, and faiss-cpu); they are imported only when used, so BM25, the
query builder and everything else work without it. Models are pinned to a
Hugging Face revision in the config, so a re-run downloads the same weights.

The tests swap in small stand-ins through the :class:`Embedder` and
:class:`Reranker` protocols.
"""

import json
from pathlib import Path
from typing import Any, Protocol

import numpy as np

from sentinelgraph.utils.logging_utils import fields, get_logger

log = get_logger(__name__)

EXTRA_HINT = (
    "Dense retrieval and reranking need the optional rag extra: "
    "pip install -r requirements-rag.lock (or pip install -e .[rag])."
)


class Embedder(Protocol):
    name: str

    def encode(self, texts: list[str]) -> np.ndarray:
        """L2-normalised float32 embeddings, one row per text."""


class Reranker(Protocol):
    name: str

    def score(self, query: str, texts: list[str]) -> np.ndarray:
        """Relevance of each text to the query (higher is more relevant)."""


def _import(module: str) -> Any:
    try:
        return __import__(module, fromlist=["_"])
    except ImportError as exc:  # pragma: no cover - depends on the environment
        raise RuntimeError(EXTRA_HINT) from exc


class SentenceTransformerEmbedder:
    """A sentence-transformers bi-encoder on CPU."""

    def __init__(
        self, model: str, revision: str | None, batch_size: int = 64, use_token: bool = False
    ) -> None:
        st = _import("sentence_transformers")
        self.name = f"{model}@{(revision or 'latest')[:12]}"
        self.batch_size = batch_size
        self._model = st.SentenceTransformer(
            model, revision=revision, device="cpu", token=None if use_token else False
        )

    def encode(self, texts: list[str]) -> np.ndarray:
        vectors = self._model.encode(
            texts,
            batch_size=self.batch_size,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        )
        return np.asarray(vectors, dtype=np.float32)


class CrossEncoderReranker:
    """A sentence-transformers cross-encoder on CPU."""

    def __init__(
        self, model: str, revision: str | None, batch_size: int = 64, use_token: bool = False
    ) -> None:
        st = _import("sentence_transformers")
        self.name = f"{model}@{(revision or 'latest')[:12]}"
        self.batch_size = batch_size
        self._model = st.CrossEncoder(
            model,
            revision=revision,
            device="cpu",
            max_length=512,
            token=None if use_token else False,
        )

    def score(self, query: str, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.zeros(0)
        scores = self._model.predict(
            [(query, t) for t in texts], batch_size=self.batch_size, show_progress_bar=False
        )
        return np.asarray(scores, dtype=float)


class DenseIndex:
    """Exact inner-product search (cosine, on normalised vectors) with FAISS."""

    def __init__(self, vectors: np.ndarray) -> None:
        faiss = _import("faiss")
        vectors = np.ascontiguousarray(vectors, dtype=np.float32)
        self.size = vectors.shape[0]
        self._index = faiss.IndexFlatIP(vectors.shape[1])
        self._index.add(vectors)

    def scores(self, query_vector: np.ndarray) -> np.ndarray:
        """Cosine similarity of the query to every stored vector, in storage order."""
        q = np.ascontiguousarray(query_vector.reshape(1, -1), dtype=np.float32)
        sims, ids = self._index.search(q, self.size)
        out = np.full(self.size, -np.inf)
        out[ids[0]] = sims[0]
        return out


def cached_embeddings(
    embedder: Embedder, texts: list[str], cache_dir: Path, corpus_hash: str
) -> np.ndarray:
    """Chunk embeddings, cached on disk per model and corpus."""
    slug = "".join(c if c.isalnum() else "_" for c in embedder.name)
    vec_file = cache_dir / f"{slug}-{corpus_hash[:12]}.npy"
    meta_file = vec_file.with_suffix(".json")
    if vec_file.exists() and meta_file.exists():
        meta = json.loads(meta_file.read_text(encoding="utf-8"))
        if meta.get("corpus_hash") == corpus_hash and meta.get("model") == embedder.name:
            vectors: np.ndarray = np.load(vec_file)
            return vectors
    log.info("attack_embedding", extra=fields(model=embedder.name, chunks=len(texts)))
    vectors = embedder.encode(texts)
    cache_dir.mkdir(parents=True, exist_ok=True)
    np.save(vec_file, vectors)
    meta_file.write_text(
        json.dumps({"model": embedder.name, "corpus_hash": corpus_hash, "rows": len(texts)}),
        encoding="utf-8",
    )
    return vectors
