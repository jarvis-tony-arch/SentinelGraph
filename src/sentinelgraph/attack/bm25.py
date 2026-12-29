"""Okapi BM25 over the ATT&CK chunks (no extra dependency).

Scores use the non-negative Lucene IDF, ``log(1 + (N - df + 0.5) / (df + 0.5))``.
The tokenizer lowercases, keeps letters and digits (so ``T1021`` and
``4624`` are tokens), drops English stopwords, and strips a few common
suffixes so that "logons", "logon" and "logged" meet. It is deliberately
crude: no stemmer dependency, and the same function runs on queries and
documents.
"""

import re
from collections import Counter
from collections.abc import Sequence

import numpy as np
from scipy import sparse

_TOKEN = re.compile(r"[a-z0-9]+")
STOPWORDS = frozenset(
    """a about above after again against all also am an and any are as at be because been
    before being below between both but by can could did do does doing down during each
    few for from further had has have having he her here hers him his how i if in into is
    it its itself just may me might more most must my no nor not now of off on once only
    or other our out over own same she should so some such than that the their them then
    there these they this those through to too under until up us very was we were what
    when where which while who whom why will with would you your""".split()  # noqa: SIM905
)
_SUFFIXES = ("ations", "ation", "ments", "ment", "ings", "ing", "ies", "ed", "es", "s")


def stem(word: str) -> str:
    """Strip one common suffix (keeping at least 4 characters) and a final ``e``."""
    for suffix in _SUFFIXES:
        if word.endswith(suffix) and len(word) - len(suffix) >= 4:
            word = word[: -len(suffix)] + ("y" if suffix == "ies" else "")
            break
    if word.endswith("e") and len(word) > 4:
        word = word[:-1]
    return word


def tokenize(text: str) -> list[str]:
    return [stem(t) for t in _TOKEN.findall(text.lower()) if t not in STOPWORDS]


class BM25:
    """BM25 index over a fixed list of documents."""

    def __init__(self, documents: Sequence[str], k1: float = 1.5, b: float = 0.75) -> None:
        self.k1, self.b = k1, b
        vocab: dict[str, int] = {}
        rows, cols, vals = [], [], []
        lengths = np.zeros(len(documents))
        for i, doc in enumerate(documents):
            counts = Counter(tokenize(doc))
            lengths[i] = sum(counts.values())
            for term, n in counts.items():
                rows.append(i)
                cols.append(vocab.setdefault(term, len(vocab)))
                vals.append(n)
        self.vocab = vocab
        tf = sparse.csc_matrix(
            (np.asarray(vals, dtype=float), (rows, cols)), shape=(len(documents), len(vocab))
        )
        df = np.diff(tf.indptr)
        n_docs = len(documents)
        self.idf = np.log1p((n_docs - df + 0.5) / (df + 0.5))
        avgdl = lengths.mean() if n_docs else 0.0
        norm = k1 * (1 - b + b * lengths / avgdl) if avgdl else np.full(n_docs, k1)
        # Precompute the saturated term weight of every (document, term) entry.
        weights = tf.tocoo()
        data = weights.data * (k1 + 1) / (weights.data + norm[weights.row])
        self._weights = sparse.csc_matrix((data, (weights.row, weights.col)), shape=tf.shape)
        self.n_docs = n_docs

    def scores(self, query: str) -> np.ndarray:
        """BM25 score of every document; a query term counts once per occurrence."""
        out = np.zeros(self.n_docs)
        for term, n in Counter(tokenize(query)).items():
            j = self.vocab.get(term)
            if j is None:
                continue
            column = self._weights.getcol(j)
            out[column.indices] += n * self.idf[j] * column.data
        return out
