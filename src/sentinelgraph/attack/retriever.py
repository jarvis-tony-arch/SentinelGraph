"""Hybrid retrieval of ATT&CK techniques: BM25 + dense, fused, then reranked.

Every retriever scores chunks; a technique's score is its best chunk's
score, so a technique is ranked once however many chunks it has.

* ``bm25``: lexical, on chunks. Techniques with no query term are not ranked.
* ``dense``: cosine similarity of sentence embeddings (FAISS, exact).
* ``hybrid``: reciprocal rank fusion of the two technique rankings,
  ``sum 1 / (rrf_k + rank)`` over the top ``candidates`` of each
  (Cormack, Clarke and Buettcher, 2009). Fusion uses ranks only, so the two
  score scales never need calibrating.
* ``hybrid_rerank``: the top ``rerank_candidates`` fused techniques are
  re-scored by a cross-encoder that reads the query together with each
  technique's best BM25 chunk and best dense chunk; the technique keeps the
  higher of the two. Techniques below the cut keep their fused order.

Ties are broken by ATT&CK ID, so rankings are deterministic.
"""

from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np

from sentinelgraph.attack.bm25 import BM25
from sentinelgraph.attack.corpus import Corpus
from sentinelgraph.attack.models import (
    EXTRA_HINT,
    DenseIndex,
    Embedder,
    Reranker,
    cached_embeddings,
)
from sentinelgraph.config.settings import AttackConfig

MODES = ("bm25", "dense", "hybrid", "hybrid_rerank")


@dataclass
class Hit:
    rank: int
    technique_id: str
    name: str
    tactics: list[str]
    platforms: list[str]
    url: str
    score: float
    chunk_id: str
    snippet: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class _Ranking:
    order: np.ndarray  # technique indices, best first
    scores: np.ndarray  # one per technique index (all techniques)
    best_chunk: np.ndarray  # best chunk index per technique (-1 if none)


def rrf(rankings: Sequence[np.ndarray], n: int, k: int) -> np.ndarray:
    """Reciprocal rank fusion score of each of ``n`` items."""
    fused = np.zeros(n)
    for order in rankings:
        fused[order] += 1.0 / (k + np.arange(1, len(order) + 1))
    return fused


def order_by(scores: np.ndarray, keep: np.ndarray | None = None) -> np.ndarray:
    """Indices by descending score, ties by index; only where ``keep`` is true."""
    idx = np.arange(len(scores)) if keep is None else np.flatnonzero(keep)
    return idx[np.lexsort((idx, -scores[idx]))]


class AttackRetriever:
    """Search ATT&CK techniques by text, in any of :data:`MODES`."""

    def __init__(
        self,
        corpus: Corpus,
        cfg: AttackConfig,
        embedder: Embedder | None = None,
        reranker: Reranker | None = None,
        cache_dir: Path | None = None,
    ) -> None:
        self.cfg = cfg
        self.corpus = corpus
        self.technique_ids = sorted(corpus.techniques)
        position = {t: i for i, t in enumerate(self.technique_ids)}
        self._chunk_tech = np.array([position[c.technique_id] for c in corpus.chunks])
        texts = [c.text for c in corpus.chunks]
        self.bm25 = BM25(texts, k1=cfg.bm25_k1, b=cfg.bm25_b)
        self.embedder = embedder
        self.reranker = reranker
        self._dense: DenseIndex | None = None
        if embedder is not None:
            if cache_dir is None:
                vectors = embedder.encode(texts)
            else:
                vectors = cached_embeddings(
                    embedder, texts, cache_dir, corpus.manifest["corpus_hash"]
                )
            self._dense = DenseIndex(vectors)

    @property
    def available_modes(self) -> list[str]:
        modes = ["bm25"]
        if self._dense is not None:
            modes += ["dense", "hybrid"]
            if self.reranker is not None:
                modes.append("hybrid_rerank")
        return modes

    def _by_technique(self, chunk_scores: np.ndarray, positive_only: bool) -> _Ranking:
        n = len(self.technique_ids)
        scores = np.full(n, -np.inf)
        np.maximum.at(scores, self._chunk_tech, chunk_scores)
        # Best chunk per technique: highest score, then lowest chunk index.
        chunk_order = np.lexsort((np.arange(len(chunk_scores)), -chunk_scores))
        best = np.full(n, -1)
        for c in chunk_order[::-1]:
            best[self._chunk_tech[c]] = c
        keep = scores > 0 if positive_only else np.isfinite(scores)
        return _Ranking(order_by(scores, keep), scores, best)

    def _lexical(self, query: str) -> _Ranking:
        return self._by_technique(self.bm25.scores(query), positive_only=True)

    def _semantic(self, query: str) -> _Ranking:
        if self._dense is None or self.embedder is None:
            raise RuntimeError(EXTRA_HINT)
        vector = self.embedder.encode([query])[0]
        return self._by_technique(self._dense.scores(vector), positive_only=False)

    def _hit(self, rank: int, tech: int, score: float, chunk: int) -> Hit:
        t = self.corpus.techniques[self.technique_ids[tech]]
        text = self.corpus.chunks[chunk].text if chunk >= 0 else ""
        return Hit(
            rank=rank,
            technique_id=t.technique_id,
            name=t.full_name,
            tactics=t.tactics,
            platforms=t.platforms,
            url=t.url,
            score=float(score),
            chunk_id=self.corpus.chunks[chunk].chunk_id if chunk >= 0 else "",
            snippet=text,
        )

    def search(self, query: str, k: int | None = None, mode: str = "hybrid_rerank") -> list[Hit]:
        """The top ``k`` techniques for ``query``."""
        if mode not in MODES:
            raise ValueError(f"Unknown mode {mode!r}; choose from {', '.join(MODES)}")
        k = k or self.cfg.top_k
        if mode == "hybrid_rerank" and self.reranker is None:
            raise RuntimeError(EXTRA_HINT)
        lexical = self._lexical(query)
        if mode == "bm25":
            top = lexical.order[:k]
            return [
                self._hit(r + 1, t, lexical.scores[t], lexical.best_chunk[t])
                for r, t in enumerate(top)
            ]
        semantic = self._semantic(query)
        if mode == "dense":
            top = semantic.order[:k]
            return [
                self._hit(r + 1, t, semantic.scores[t], semantic.best_chunk[t])
                for r, t in enumerate(top)
            ]

        n = len(self.technique_ids)
        cut = self.cfg.candidates
        fused = rrf([lexical.order[:cut], semantic.order[:cut]], n, self.cfg.rrf_k)
        order = order_by(fused, fused > 0)
        lex_rank = np.full(n, np.inf)
        lex_rank[lexical.order] = np.arange(len(lexical.order))
        sem_rank = np.full(n, np.inf)
        sem_rank[semantic.order] = np.arange(len(semantic.order))

        def shown_chunk(t: int) -> int:
            better_lexical = lex_rank[t] < sem_rank[t]
            return int(lexical.best_chunk[t] if better_lexical else semantic.best_chunk[t])

        if mode == "hybrid":
            return [self._hit(r + 1, t, fused[t], shown_chunk(t)) for r, t in enumerate(order[:k])]

        assert self.reranker is not None
        head = order[: self.cfg.rerank_candidates]
        pairs: list[tuple[int, int]] = []  # (technique, chunk)
        for t in head:
            for c in dict.fromkeys([int(lexical.best_chunk[t]), int(semantic.best_chunk[t])]):
                if c >= 0:
                    pairs.append((int(t), c))
        texts = [self.corpus.chunks[c].text for _, c in pairs]
        chunk_scores = self.reranker.score(query, texts)
        rerank_score = np.full(n, -np.inf)
        rerank_chunk = np.full(n, -1)
        for (t, c), s in zip(pairs, chunk_scores, strict=True):
            if s > rerank_score[t]:
                rerank_score[t], rerank_chunk[t] = s, c
        head = head[np.lexsort((head, -rerank_score[head]))]
        hits = [
            self._hit(r + 1, t, rerank_score[t], int(rerank_chunk[t]))
            for r, t in enumerate(head[:k])
        ]
        for t in order[len(head) : len(head) + max(0, k - len(hits))]:
            hits.append(self._hit(len(hits) + 1, t, fused[t], shown_chunk(t)))
        return hits


def build_retriever(
    corpus: Corpus, cfg: AttackConfig, attack_dir: Path, dense: bool = True
) -> AttackRetriever:
    """The retriever with the configured models (BM25 only when ``dense`` is false)."""
    embedder = reranker = None
    if dense:
        from sentinelgraph.attack.models import CrossEncoderReranker, SentenceTransformerEmbedder

        embedder = SentenceTransformerEmbedder(
            cfg.embedder, cfg.embedder_revision, cfg.batch_size, cfg.use_hf_token
        )
        reranker = CrossEncoderReranker(
            cfg.reranker, cfg.reranker_revision, cfg.batch_size, cfg.use_hf_token
        )
    return AttackRetriever(
        corpus, cfg, embedder=embedder, reranker=reranker, cache_dir=attack_dir / "embeddings"
    )
