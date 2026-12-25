import json

import numpy as np
import pandas as pd
import pytest
from scipy import sparse
from typer.testing import CliRunner

from sentinelgraph.cli import app
from sentinelgraph.config.settings import (
    SYNTHETIC_AUTH_FILE,
    SYNTHETIC_REDTEAM_FILE,
    SYNTHETIC_SPLITS,
    EvaluationConfig,
    LinkModelConfig,
    Settings,
)
from sentinelgraph.graph.build import write_graph_tables
from sentinelgraph.graph.learned import (
    LEARNED_FEATURES,
    LEARNED_MANIFEST,
    embed,
    embedding_graph,
    ensure_learned,
    fit_link_model,
    learned_features,
    node2vec_walks,
    score_edges,
)
from sentinelgraph.graph.report import run_attack_paths
from sentinelgraph.ingest.chunked import ingest_auth, ingest_redteam

runner = CliRunner()
SMALL = LinkModelConfig(embedding_dim=8, walks_per_node=5, walk_length=10, epochs=2)


@pytest.fixture(scope="module")
def graph_dir(tmp_path_factory):
    root = tmp_path_factory.mktemp("learned")
    ingest_auth(SYNTHETIC_AUTH_FILE, root / "parquet")
    ingest_redteam(SYNTHETIC_REDTEAM_FILE, root / "parquet")
    write_graph_tables(root / "parquet", root / "graph", 0, 2)
    return root


def _line(n):
    rows = np.arange(n - 1)
    a = sparse.coo_matrix((np.ones(n - 1), (rows, rows + 1)), shape=(n, n))
    return (a + a.T).tocsr()


# --------------------------------------------------------------------------- #
# Walks and embeddings
# --------------------------------------------------------------------------- #
def test_walks_follow_edges_and_are_reproducible():
    rng = np.random.default_rng(3)
    a = sparse.random(30, 30, density=0.15, random_state=3, data_rvs=lambda k: rng.random(k) + 0.1)
    adj = (a + a.T).tocsr()
    walks = node2vec_walks(adj, 3, 12, 1.0, 0.5, seed=7)
    has_edge = np.diff(adj.indptr) > 0
    assert walks.shape == (3 * has_edge.sum(), 12)
    dense = adj.toarray() > 0
    assert dense[walks[:, :-1], walks[:, 1:]].all()
    assert np.array_equal(walks, node2vec_walks(adj, 3, 12, 1.0, 0.5, seed=7))


def test_return_parameter_controls_backtracking():
    adj = _line(50)

    def backtrack(p, q):
        walks = node2vec_walks(adj, 20, 20, p, q, seed=0)
        interior = (walks[:, 1:-1] > 0) & (walks[:, 1:-1] < 49)
        return (walks[:, 2:] == walks[:, :-2])[interior].mean()

    # On a line, a step from an interior node either goes back or forward.
    assert backtrack(0.01, 1.0) > 0.95
    assert backtrack(100.0, 1.0) < 0.05
    assert 0.35 < backtrack(1.0, 1.0) < 0.65


def test_embeddings_are_deterministic_and_unit_length():
    walks = node2vec_walks(_line(20), 5, 10, 1.0, 1.0, seed=0)
    first, second = embed(walks, 20, SMALL), embed(walks, 20, SMALL)
    assert np.array_equal(first, second)
    assert np.allclose(np.linalg.norm(first, axis=1), 1.0, atol=1e-5)


def test_embedding_graph_weights_by_days():
    edges = pd.DataFrame(
        {
            "day": [0, 1, 1],
            "user": ["a", "a", "a"],
            "src": ["H1", "H1", "H1"],
            "dst": ["H2", "H2", "H1"],
        }
    )
    adj, nodes = embedding_graph(edges)
    u, h1, h2 = nodes["u:a"], nodes["h:H1"], nodes["h:H2"]
    assert adj[u, h1] == 2 and adj[u, h2] == 2  # both days
    assert adj[h1, h2] == 2 and adj[h2, h1] == 2  # undirected
    assert adj[h1, h1] == 0  # local logons make no host-host edge


# --------------------------------------------------------------------------- #
# The model
# --------------------------------------------------------------------------- #
def _two_teams(days=3, seed=0):
    """Team A works on hosts A*, team B on hosts B*; each day a random subset."""
    rng = np.random.default_rng(seed)
    rows = []
    for day in range(days):
        for team in "AB":
            for u in range(15):
                for h in rng.choice(12, size=6, replace=False):
                    rows.append((day, f"{team}u{u}", f"{team}w{u % 5}", f"{team}h{h}"))
    return pd.DataFrame(rows, columns=["day", "user", "src", "dst"]).assign(first_ts=0)


def test_model_finds_pairs_that_cross_teams_surprising():
    edges = _two_teams()
    cfg = LinkModelConfig(embedding_dim=16, walks_per_node=10, walk_length=20, epochs=5)
    model, info = fit_link_model(edges, (0, 2), cfg)
    assert info["holdout"] == "user-host pairs of day 2"
    assert info["scorer_auc_on_training_pairs"] > 0.8
    same = model.surprise(pd.Series(["Au1", "Bu2"]), pd.Series(["Ah3", "Bh4"]))
    cross = model.surprise(pd.Series(["Au1", "Bu2"]), pd.Series(["Bh3", "Ah4"]))
    assert (cross > same).all()


def test_single_day_fit_holds_out_pairs():
    edges = _two_teams(days=1)
    model, info = fit_link_model(edges, (0, 0), SMALL)
    assert info["holdout"].startswith("random 20%")
    assert info["positives"] == round(0.2 * len(edges[["user", "dst"]].drop_duplicates()))
    unknown = model.surprise(pd.Series(["nobody"]), pd.Series(["Ah1"]))
    assert np.isfinite(unknown).all()
    assert not model.known(pd.Series(["nobody"]), pd.Series(["Ah1"]))[0]


def test_no_pairs_to_train_on():
    edges = pd.DataFrame({"day": [0], "user": ["a"], "src": ["H"], "dst": ["H"], "first_ts": [0]})
    with pytest.raises(ValueError, match="No user-host pairs"):
        fit_link_model(edges, (0, 0), SMALL)


def test_features_cover_every_user_day():
    edges = _two_teams(days=2)
    edges.loc[len(edges)] = [1, "local_only", "Lw", "Lw", 0]
    model, _ = fit_link_model(edges, (0, 1), SMALL)
    scores = score_edges(edges, model)
    assert (scores["user"] != "local_only").all()
    feats = learned_features(edges, scores)
    assert len(feats) == len(edges[["day", "user"]].drop_duplicates())
    local = feats[feats["user"] == "local_only"].iloc[0]
    assert local["learned_link_max"] == 0 and local["learned_link_top3"] == 0
    one = feats[(feats["user"] == "Au0") & (feats["day"] == 1)].iloc[0]
    mine = scores[(scores["user"] == "Au0") & (scores["day"] == 1)]["surprise"]
    assert one["learned_link_max"] == pytest.approx(mine.max())
    assert one["learned_link_top3"] == pytest.approx(mine.nlargest(3).sum())


# --------------------------------------------------------------------------- #
# Storage, reports and CLI
# --------------------------------------------------------------------------- #
def test_ensure_learned_reuses_and_rebuilds(graph_dir):
    g = graph_dir / "graph"
    path = ensure_learned(g, (0, 0), SMALL)
    mtime = path.stat().st_mtime_ns
    assert ensure_learned(g, (0, 0), SMALL).stat().st_mtime_ns == mtime
    ensure_learned(g, (0, 1), SMALL)
    manifest = json.loads((g / LEARNED_MANIFEST).read_text())
    assert manifest["fit_days"] == [0, 1]
    assert set(LEARNED_FEATURES) <= set(pd.read_parquet(path).columns)


def test_learned_attack_paths(graph_dir, tmp_path):
    settings = Settings()
    settings.evaluation = EvaluationConfig(
        splits=dict(SYNTHETIC_SPLITS), seeds=[0], bootstrap_samples=10
    )
    settings.link_model = SMALL
    paths, summary = run_attack_paths(
        settings, graph_dir / "parquet", graph_dir / "graph", tmp_path, model="learned"
    )
    assert paths["markdown"].name == "attack_paths_learned.md"
    assert summary["model"] == "learned"
    assert summary["redteam_hops_scored"] <= summary["redteam_hops"]
    assert "--model learned" in paths["markdown"].read_text()
    with pytest.raises(ValueError, match="model"):
        run_attack_paths(
            settings, graph_dir / "parquet", graph_dir / "graph", tmp_path, model="gnn"
        )


def test_attack_paths_command_with_learned_model(tmp_path):
    result = runner.invoke(
        app, ["attack-paths", "--synthetic", "--model", "learned", "--output-dir", str(tmp_path)]
    )
    assert result.exit_code == 0, result.output
    assert (tmp_path / "attack_paths_learned.md").is_file()
