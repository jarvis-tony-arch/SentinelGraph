"""Learned link prediction: node2vec embeddings and a logistic link scorer.

The explainable link-anomaly model (``graph/builder.py``) scores only *new*
user->host edges. This model scores every machine-to-machine authentication a
user makes on a day, including edges the user has used before, by how well
the user fits the destination in a graph learned from the fit window.

Self-supervised, fitted once on the fit window, never on labels:

1. **Graph.** An undirected graph of users and hosts from the fit window's
   edges: user--source host, user--destination host and source--destination
   host, weighted by the number of days each pair was seen.
2. **Embeddings.** node2vec: biased second-order random walks (return
   parameter ``p``, in-out parameter ``q``) fed to a skip-gram model
   (``gensim`` Word2Vec). The walks are generated here, vectorised with numpy,
   with rejection sampling for the ``p``/``q`` bias; the reference ``node2vec``
   package precomputes transition tables, which does not fit LANL's graph in
   memory.
3. **Scorer.** A logistic regression on the element-wise product of the
   (unit-length) user and host embeddings. Positives are the user->host pairs
   held out of the embedding graph: those of the last fit day, or, when the fit
   window is a single day, a random share of its pairs. Each positive gets one
   negative with the same user and a destination drawn from the positives'
   destinations, so host popularity is the same in both classes and the scorer
   learns whether *this* user fits *this* host, not how busy the host is
   (rarity is the explainable model's job).
4. **Scores.** ``surprise = -log P(link)`` for every (day, user, destination)
   with ``src != dst``. A user or host absent from the fit graph has a zero
   embedding, and its score is the scorer's intercept.

Days inside the fit window are scored with a model that saw them, so their
values are in-sample. The harness evaluates validate and test days only.
"""

import json
import time
import zlib
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy import sparse

from sentinelgraph import __version__
from sentinelgraph.config.settings import LinkModelConfig
from sentinelgraph.graph.build import EDGES_FILE, GRAPH_MANIFEST
from sentinelgraph.utils.logging_utils import fields, get_logger
from sentinelgraph.utils.run_info import PeakMemory, git_commit

logger = get_logger(__name__)

LEARNED_FEATURES = ["learned_link_max", "learned_link_top3"]
LEARNED_EDGE_COLUMNS = ["day", "user", "dst", "first_ts", "surprise", "known"]
LEARNED_FEATURES_FILE = "learned_user_day.parquet"
LEARNED_EDGES_FILE = "learned_edge_scores.parquet"
LEARNED_MANIFEST = "manifest_learned.json"
# Bump when the model's definition changes, so stored tables are rebuilt.
LEARNED_VERSION = 1
_MAX_REJECTIONS = 50


# --------------------------------------------------------------------------- #
# node2vec walks
# --------------------------------------------------------------------------- #
def node2vec_walks(
    adj: sparse.csr_matrix,
    walks_per_node: int,
    walk_length: int,
    p: float,
    q: float,
    seed: int = 0,
) -> np.ndarray:
    """Biased random walks on a weighted undirected graph, all walkers at once.

    Returns an int32 array of shape (walks, walk_length). Each node with a
    neighbour starts ``walks_per_node`` walks. The next node is drawn in
    proportion to edge weight, then accepted with probability proportional to
    1/p (back to the previous node), 1 (a neighbour of the previous node) or
    1/q (further away): the node2vec transition, by rejection sampling.
    """
    adj = sparse.csr_matrix(adj)
    adj.sort_indices()
    n = adj.shape[0]
    indptr = adj.indptr.astype(np.int64)
    indices = adj.indices.astype(np.int64)
    weights = adj.data.astype(np.float64)
    degree = np.diff(indptr)
    rng = np.random.default_rng(seed)
    starts = np.repeat(np.flatnonzero(degree > 0), walks_per_node)
    rng.shuffle(starts)
    walks = np.empty((len(starts), walk_length), dtype=np.int32)
    if not len(starts):
        return walks
    cum = np.cumsum(weights)
    before = np.concatenate([[0.0], cum])[indptr[:-1]]
    total = np.concatenate([[0.0], cum])[indptr[1:]] - before
    keys = np.repeat(np.arange(n, dtype=np.int64), degree) * n + indices

    def neighbour(cur: np.ndarray) -> np.ndarray:
        r = before[cur] + rng.random(len(cur)) * total[cur]
        pos = np.searchsorted(cum, r, side="right")
        picked: np.ndarray = indices[np.clip(pos, indptr[cur], indptr[cur + 1] - 1)]
        return picked

    def adjacent(a: np.ndarray, b: np.ndarray) -> np.ndarray:
        k = a * n + b
        i = np.minimum(np.searchsorted(keys, k), len(keys) - 1)
        return np.asarray(keys[i] == k)

    walks[:, 0] = starts
    walks[:, 1] = neighbour(starts.astype(np.int64))
    top = max(1.0 / p, 1.0, 1.0 / q)
    for t in range(2, walk_length):
        prev = walks[:, t - 2].astype(np.int64)
        cur = walks[:, t - 1].astype(np.int64)
        nxt = neighbour(cur)
        todo = np.arange(len(cur))
        for _ in range(_MAX_REJECTIONS):
            cand = nxt[todo]
            back = cand == prev[todo]
            w = np.where(back, 1.0 / p, np.where(adjacent(prev[todo], cand), 1.0, 1.0 / q))
            rejected = rng.random(len(todo)) * top >= w
            todo = todo[rejected]
            if not len(todo):
                break
            nxt[todo] = neighbour(cur[todo])
        walks[:, t] = nxt
    return walks


class _Walks:
    """Restartable corpus of walks as token lists, for gensim."""

    def __init__(self, walks: np.ndarray, n_nodes: int) -> None:
        self.walks = walks
        self.tokens = [str(i) for i in range(n_nodes)]

    def __iter__(self) -> Iterator[list[str]]:
        tokens = self.tokens
        for walk in self.walks:
            yield [tokens[i] for i in walk]


def _stable_hash(token: str) -> int:
    # gensim seeds each vector with hash(token); Python's str hash changes
    # between processes, which would make embeddings irreproducible.
    return zlib.crc32(token.encode())


def embed(walks: np.ndarray, n_nodes: int, cfg: LinkModelConfig) -> np.ndarray:
    """Skip-gram embeddings of the walk tokens; rows are unit length."""
    from gensim.models import Word2Vec

    vectors = np.zeros((n_nodes, cfg.embedding_dim), dtype=np.float32)
    if not walks.size:
        return vectors
    model = Word2Vec(
        sentences=_Walks(walks, n_nodes),
        vector_size=cfg.embedding_dim,
        window=cfg.window,
        min_count=1,
        sg=1,
        negative=5,
        workers=1,  # one worker: the only deterministic setting
        seed=cfg.seed,
        epochs=cfg.epochs,
        hashfxn=_stable_hash,
    )
    for token, row in model.wv.key_to_index.items():
        vectors[int(token)] = model.wv.vectors[row]
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    return np.asarray(np.divide(vectors, norms, out=np.zeros_like(vectors), where=norms > 0))


# --------------------------------------------------------------------------- #
# Graph, scorer and scores
# --------------------------------------------------------------------------- #
def embedding_graph(edges: pd.DataFrame) -> tuple[sparse.csr_matrix, dict[str, int]]:
    """Undirected user/host graph, weighted by days seen. Node names: u:<user>, h:<host>."""
    users = "u:" + edges["user"].astype(str)
    src = "h:" + edges["src"].astype(str)
    dst = "h:" + edges["dst"].astype(str)
    net = (edges["src"] != edges["dst"]).to_numpy()
    pairs = pd.DataFrame(
        {
            "a": pd.concat([users, users, src[net]], ignore_index=True),
            "b": pd.concat([src, dst, dst[net]], ignore_index=True),
            "day": pd.concat([edges["day"], edges["day"], edges["day"][net]], ignore_index=True),
        }
    ).drop_duplicates()
    weight = pairs.groupby(["a", "b"]).size().reset_index(name="w")
    codes, names = pd.factorize(pd.concat([weight["a"], weight["b"]], ignore_index=True))
    a, b = codes[: len(weight)], codes[len(weight) :]
    w = weight["w"].to_numpy(dtype=np.float64)
    n = len(names)
    adj = sparse.coo_matrix(
        (np.concatenate([w, w]), (np.concatenate([a, b]), np.concatenate([b, a]))), shape=(n, n)
    ).tocsr()
    adj.sum_duplicates()
    return adj, {str(name): i for i, name in enumerate(names)}


@dataclass
class LinkModel:
    """Embeddings plus the logistic scorer on their element-wise product."""

    nodes: dict[str, int]
    vectors: np.ndarray
    scorer: Any

    def _rows(self, prefix: str, names: pd.Series) -> np.ndarray:
        index = pd.Series(self.nodes)
        rows = (prefix + names.astype(str)).map(index)
        out = np.zeros((len(names), self.vectors.shape[1]), dtype=np.float32)
        known = rows.notna().to_numpy()
        out[known] = self.vectors[rows[known].astype(int).to_numpy()]
        return out

    def known(self, users: pd.Series, hosts: pd.Series) -> np.ndarray:
        index = set(self.nodes)
        u = ("u:" + users.astype(str)).isin(index).to_numpy()
        h = ("h:" + hosts.astype(str)).isin(index).to_numpy()
        return np.asarray(u & h)

    def features(self, users: pd.Series, hosts: pd.Series) -> np.ndarray:
        product: np.ndarray = self._rows("u:", users) * self._rows("h:", hosts)
        return product

    def surprise(self, users: pd.Series, hosts: pd.Series) -> np.ndarray:
        """-log P(link) for each (user, host) pair."""
        if not len(users):
            return np.zeros(0)
        prob = self.scorer.predict_proba(self.features(users, hosts))[:, 1]
        return np.asarray(-np.log(np.clip(prob, 1e-9, 1.0)))


def fit_link_model(
    edges: pd.DataFrame, fit_days: tuple[int, int], cfg: LinkModelConfig
) -> tuple[LinkModel, dict[str, Any]]:
    """Embed the fit window's graph and train the scorer on held-out pairs."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    first, last = fit_days
    fit = edges[edges["day"].between(first, last)]
    net = fit[fit["src"] != fit["dst"]]
    if last > first:
        graph_rows = fit[fit["day"] < last]
        positives = net.loc[net["day"] == last, ["user", "dst"]].drop_duplicates()
        holdout = f"user-host pairs of day {last}"
    else:
        pairs = net[["user", "dst"]].drop_duplicates()
        positives = pairs.sample(frac=cfg.holdout_share, random_state=cfg.seed)
        held = fit.merge(positives, on=["user", "dst"], how="left", indicator=True)
        graph_rows = fit[(held["_merge"] == "left_only").to_numpy()]
        holdout = f"random {cfg.holdout_share:.0%} of day {first}'s user-host pairs"
    if positives.empty:
        raise ValueError("No user-host pairs to train the link scorer on")

    adj, nodes = embedding_graph(graph_rows)
    walks = node2vec_walks(adj, cfg.walks_per_node, cfg.walk_length, cfg.p, cfg.q, cfg.seed)
    vectors = embed(walks, len(nodes), cfg)

    rng = np.random.default_rng(cfg.seed)
    negatives = pd.DataFrame(
        {
            "user": positives["user"].to_numpy(),
            "dst": rng.choice(positives["dst"].to_numpy(), size=len(positives)),
        }
    )
    clash = negatives.merge(positives, on=["user", "dst"], how="left", indicator=True)
    negatives = negatives[(clash["_merge"] == "left_only").to_numpy()]
    train = pd.concat([positives, negatives], ignore_index=True)
    y = np.r_[np.ones(len(positives)), np.zeros(len(negatives))]
    model = LinkModel(nodes, vectors, None)
    x = model.features(train["user"], train["dst"])
    scorer = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000))
    scorer.fit(x, y)
    model.scorer = scorer
    known = model.known(positives["user"], positives["dst"])
    info = {
        "fit_days": [first, last],
        "holdout": holdout,
        "graph_nodes": len(nodes),
        "graph_edges": int(adj.nnz // 2),
        "walks": len(walks),
        "walk_tokens": int(walks.size),
        "positives": len(positives),
        "negatives": len(negatives),
        "positives_with_both_nodes_embedded": float(known.mean()),
        # In-sample for the scorer (a linear model on embedding_dim inputs),
        # out-of-sample for the embeddings: a sanity check, not a result.
        "scorer_auc_on_training_pairs": float(roc_auc_score(y, scorer.predict_proba(x)[:, 1])),
    }
    return model, info


def score_edges(edges: pd.DataFrame, model: LinkModel) -> pd.DataFrame:
    """Learned surprise of every (day, user, destination) with ``src != dst``."""
    net = edges[edges["src"] != edges["dst"]]
    pairs = net.groupby(["day", "user", "dst"], as_index=False)["first_ts"].min()
    out = []
    for _, day in pairs.groupby("day", sort=True):
        day = day.reset_index(drop=True)
        day["surprise"] = model.surprise(day["user"], day["dst"])
        day["known"] = model.known(day["user"], day["dst"])
        out.append(day)
    if not out:
        return pd.DataFrame(columns=LEARNED_EDGE_COLUMNS)
    return pd.DataFrame(pd.concat(out, ignore_index=True)[LEARNED_EDGE_COLUMNS])


def learned_features(edges: pd.DataFrame, scores: pd.DataFrame) -> pd.DataFrame:
    """Per user-day: the most surprising edge, and the sum of the top three.

    Every user-day with any edge gets a row; users with no machine-to-machine
    edge that day score 0.
    """
    user_days = edges[["day", "user"]].drop_duplicates()
    ranked = scores.sort_values(["day", "user", "surprise"], ascending=[True, True, False])
    grouped = ranked.groupby(["day", "user"], sort=False)["surprise"]
    agg = pd.DataFrame(
        {
            "learned_link_max": grouped.max(),
            "learned_link_top3": ranked.groupby(["day", "user"], sort=False)
            .head(3)
            .groupby(["day", "user"])["surprise"]
            .sum(),
        }
    ).reset_index()
    out = user_days.merge(agg, on=["day", "user"], how="left").fillna(
        dict.fromkeys(LEARNED_FEATURES, 0.0)
    )
    return out.sort_values(["day", "user"]).reset_index(drop=True)


# --------------------------------------------------------------------------- #
# Storage
# --------------------------------------------------------------------------- #
def _graph_identity(graph_dir: Path) -> dict[str, Any]:
    manifest = json.loads((graph_dir / GRAPH_MANIFEST).read_text(encoding="utf-8"))
    keys = ["graph_version", "first_day", "last_day", "population", "graph_config", "edges"]
    return {k: manifest.get(k) for k in keys}


def learned_settings(
    graph_dir: Path, fit_days: tuple[int, int], cfg: LinkModelConfig
) -> dict[str, Any]:
    """What stored learned tables were built from; any difference means a rebuild."""
    return {
        "learned_version": LEARNED_VERSION,
        "fit_days": list(fit_days),
        "link_model": cfg.model_dump(mode="json"),
        "graph": _graph_identity(graph_dir),
    }


def write_learned_tables(
    graph_dir: Path, fit_days: tuple[int, int], cfg: LinkModelConfig
) -> tuple[Path, dict[str, Any]]:
    """Fit the model on the stored edges, score every day, write the tables."""
    started = time.perf_counter()
    memory = PeakMemory()
    graph_dir = Path(graph_dir)
    edges = pd.read_parquet(graph_dir / EDGES_FILE)
    model, info = fit_link_model(edges, fit_days, cfg)
    fitted = time.perf_counter()
    memory.sample()
    scores = score_edges(edges, model)
    features = learned_features(edges, scores)
    memory.sample()
    scores.to_parquet(graph_dir / LEARNED_EDGES_FILE, index=False)
    features.to_parquet(graph_dir / LEARNED_FEATURES_FILE, index=False)
    manifest = {
        **learned_settings(graph_dir, fit_days, cfg),
        "model": info,
        "scored_edges": len(scores),
        "scored_edges_with_both_nodes_embedded": float(scores["known"].mean()),
        "user_days": len(features),
        "fit_seconds": round(fitted - started, 2),
        "runtime_seconds": round(time.perf_counter() - started, 2),
        "peak_rss_mb": memory.peak_mb,
        "sentinelgraph_version": __version__,
        "git_commit": git_commit(),
    }
    (graph_dir / LEARNED_MANIFEST).write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8", newline="\n"
    )
    logger.info(
        "learned_link_written",
        extra=fields(path=graph_dir, user_days=len(features), seconds=manifest["runtime_seconds"]),
    )
    return graph_dir / LEARNED_FEATURES_FILE, manifest


def ensure_learned(
    graph_dir: Path, fit_days: tuple[int, int], cfg: LinkModelConfig, rebuild: bool = False
) -> Path:
    """Return the learned-feature table, fitting the model if missing or stale."""
    graph_dir = Path(graph_dir)
    path = graph_dir / LEARNED_FEATURES_FILE
    manifest_path = graph_dir / LEARNED_MANIFEST
    if path.is_file() and manifest_path.is_file() and not rebuild:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        wanted = learned_settings(graph_dir, fit_days, cfg)
        if all(manifest.get(key) == value for key, value in wanted.items()):
            logger.info("learned_link_reused", extra=fields(path=path))
            return path
        logger.info("learned_link_stale", extra=fields(path=path))
    write_learned_tables(graph_dir, fit_days, cfg)
    return path
