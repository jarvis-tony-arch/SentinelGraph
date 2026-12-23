import json

import networkx as nx
import numpy as np
import pandas as pd
import pytest
from typer.testing import CliRunner

from sentinelgraph.cli import app
from sentinelgraph.config.settings import (
    SYNTHETIC_AUTH_FILE,
    SYNTHETIC_REDTEAM_FILE,
    SYNTHETIC_SPLITS,
    EvaluationConfig,
    GraphConfig,
    Settings,
)
from sentinelgraph.evaluation.graph_compare import (
    MAIN_METHODS,
    graph_detectors,
    run_graph_evaluation,
)
from sentinelgraph.graph.build import (
    GRAPH_MANIFEST,
    build_graph_tables,
    ensure_graph,
)
from sentinelgraph.graph.builder import GRAPH_FEATURES, GraphBuilder, pagerank
from sentinelgraph.graph.edges import daily_edges
from sentinelgraph.graph.paths import (
    flagged_users,
    path_accuracy,
    reconstruct_path,
    surprise_threshold,
)
from sentinelgraph.graph.report import run_attack_paths
from sentinelgraph.ingest.accounts import POLICIES
from sentinelgraph.ingest.chunked import ingest_auth, ingest_redteam
from sentinelgraph.ingest.dataset import auth_dataset
from sentinelgraph.labels.redteam import load_redteam_parquet
from sentinelgraph.models.baselines import ColumnRanking
from sentinelgraph.models.ensemble import RankAverage

runner = CliRunner()


@pytest.fixture(scope="module")
def ingested(tmp_path_factory):
    out = tmp_path_factory.mktemp("parquet")
    ingest_auth(SYNTHETIC_AUTH_FILE, out)
    ingest_redteam(SYNTHETIC_REDTEAM_FILE, out)
    return out


@pytest.fixture(scope="module")
def tables(ingested):
    return build_graph_tables(ingested, 0, 2)


def _settings():
    settings = Settings()
    settings.evaluation = EvaluationConfig(
        splits=dict(SYNTHETIC_SPLITS), seeds=[0, 1], bootstrap_samples=30
    )
    return settings


# --------------------------------------------------------------------------- #
# Edges and graph algorithms
# --------------------------------------------------------------------------- #
def test_daily_edges_match_a_pandas_groupby(ingested):
    import pyarrow.dataset as ds

    keep = ds.field("source_account_type").isin(list(POLICIES["users_only"]))
    events = auth_dataset(ingested).to_table(filter=keep).to_pandas()
    events = events[events["day"] == 1]
    expected = (
        events.groupby(["source_user", "source_computer", "destination_computer"])
        .agg(
            events=("timestamp", "size"),
            failed=("status", lambda s: int((s == "Fail").sum())),
            first_ts=("timestamp", "min"),
            last_ts=("timestamp", "max"),
        )
        .reset_index()
    )
    got = daily_edges(ingested, 1)
    assert len(got) == len(expected)
    assert got["events"].sum() == len(events)
    assert got["failed"].sum() == expected["failed"].sum()
    assert got["first_ts"].min() == events["timestamp"].min()


def test_pagerank_matches_networkx():
    rng = np.random.default_rng(1)
    src, dst = rng.integers(0, 40, 200), rng.integers(0, 40, 200)
    weight = rng.integers(1, 5, 200)
    graph = nx.DiGraph()
    graph.add_nodes_from(range(40))
    for a, b, w in zip(src, dst, weight, strict=True):
        if graph.has_edge(a, b):
            graph[a][b]["weight"] += w
        else:
            graph.add_edge(a, b, weight=w)
    expected = nx.pagerank(graph, alpha=0.85, weight="weight", tol=1e-12, max_iter=1000)
    got = pagerank(src, dst, weight, 40, 0.85)
    assert np.allclose(got, [expected[i] for i in range(40)], atol=1e-8)


def _edges(day, rows):
    frame = pd.DataFrame(rows, columns=["user", "src", "dst"])
    frame.insert(0, "day", day)
    frame["events"] = 1
    frame["failed"] = 0
    frame["first_ts"] = day * 86400 + np.arange(len(frame))
    frame["last_ts"] = frame["first_ts"]
    return frame


def test_two_hop_reach_ignores_hubs():
    builder = GraphBuilder(GraphConfig(hub_share=0.1))  # 1 of 7 hosts: H
    # Day 0: A works on W1 and W1 talks to S1; a hub H links to everything.
    day0 = [("A", "W1", "W1"), ("A", "W1", "S1"), ("B", "S1", "S2")]
    day0 += [("ADM", "H", h) for h in ["W1", "S1", "S2", "X1", "X2", "X3"]]
    builder.add_day(0, _edges(0, day0))
    # Day 1: A reaches S2 (W1 -> S1 -> S2: 2 hops) and X1 (only via the hub).
    out = builder.add_day(1, _edges(1, [("A", "W1", "S2"), ("A", "W1", "X1")]))
    row = out.features.set_index("user").loc["A"]
    assert row["two_hop_reach_growth"] == 1  # X1 only


def test_link_terms_follow_their_definitions(tables):
    edges, features, scores, _ = tables
    day2 = scores[scores["day"] == 2]
    history = edges[edges["day"] < 2]
    users_seen = history["user"].nunique()
    host_users = history.groupby("dst")["user"].nunique()
    expected_rarity = -np.log((day2["dst"].map(host_users).fillna(0) + 1) / (users_seen + 2))
    assert np.allclose(day2["rarity"], expected_rarity)
    assert np.allclose(day2["surprise"], day2["rarity"] + day2["community"] + day2["novelty"])
    # The day's maximum feature is the maximum edge surprise of each user.
    best = day2.groupby("user")["surprise"].max()
    feat = features[features["day"] == 2].set_index("user")["link_surprise_max"]
    assert np.allclose(feat.loc[best.index], best)


def test_graph_features_never_use_later_days(ingested, tables):
    _, full, full_scores, _ = tables
    _, early, early_scores, _ = build_graph_tables(ingested, 0, 1)
    pd.testing.assert_frame_equal(early, full[full["day"] <= 1].reset_index(drop=True))
    pd.testing.assert_frame_equal(
        early_scores, full_scores[full_scores["day"] <= 1].reset_index(drop=True)
    )


def test_first_day_has_no_history(tables):
    _, features, _, stats = tables
    day0 = features[features["day"] == 0]
    for col in ["degree_change", "pagerank_shift", "new_edge_max_pagerank"]:
        assert (day0[col] == 0).all(), col
    assert stats[0]["communities"] == 0
    assert stats[1]["communities_refreshed"]


def test_planted_attacker_has_the_most_surprising_edges(tables):
    _, features, _, _ = tables
    day1 = features[features["day"] == 1].set_index("user")
    assert day1["link_surprise_max"].idxmax() == "U212@DOM1"


# --------------------------------------------------------------------------- #
# Attack paths
# --------------------------------------------------------------------------- #
def test_attack_path_of_the_planted_attacker(ingested, tables):
    edges, _, scores, _ = tables
    threshold = surprise_threshold(scores, 0, 2, 0.9)
    hops = reconstruct_path("U180@DOM1", [2], edges, scores, threshold, 25)
    assert len(hops) > 5
    assert hops["time"].is_monotonic_increasing
    assert (hops["src"] != hops["dst"]).all()
    accuracy = path_accuracy(hops, load_redteam_parquet(ingested), "U180@DOM1", [2])
    assert accuracy["precision"] == 1.0
    assert 0 < accuracy["recall"] <= 1


def test_threshold_needs_history():
    scores = pd.DataFrame({"day": [0, 0], "surprise": [1.0, 2.0]})
    with pytest.raises(ValueError, match="No scored edges"):
        surprise_threshold(scores, 0, 1, 0.9)


def test_path_accuracy_without_attack_on_the_flagged_days():
    hops = pd.DataFrame({"day": [3], "src": ["A"], "dst": ["B"]})
    redteam = pd.DataFrame(
        {"user": ["u"], "day": [5], "source_computer": ["A"], "destination_computer": ["B"]}
    )
    accuracy = path_accuracy(hops, redteam, "u", [3])
    assert accuracy["precision"] == 0.0
    assert accuracy["recall"] is None


def test_flagged_users_respect_the_budget():
    scores = pd.DataFrame(
        {"day": [1, 1, 1, 2, 2], "user": ["a", "b", "c", "a", "c"], "score": [3, 2, 1, 1, 5]}
    )
    flagged = flagged_users(scores, budget=1)
    assert list(flagged["user"]) == ["c", "a"]
    assert flagged.set_index("user").loc["c", "days"] == [2]


def test_run_attack_paths(ingested, tmp_path):
    settings = _settings()
    paths, summary = run_attack_paths(settings, ingested, tmp_path / "graph", tmp_path / "out")
    assert summary["flagged_redteam_users"] == 1
    assert summary["mean_precision"] == 1.0
    assert 0 < summary["redteam_hops_above_threshold"] <= summary["redteam_hops_on_new_edges"]
    assert summary["redteam_hops_on_new_edges"] <= summary["redteam_hops"]
    assert (tmp_path / "out" / "attack_paths" / "U180_DOM1.png").is_file()
    assert "U180@DOM1" in paths["markdown"].read_text()
    with pytest.raises(ValueError, match="split"):
        run_attack_paths(settings, ingested, tmp_path / "graph", tmp_path / "out", split="fit")


# --------------------------------------------------------------------------- #
# Comparison
# --------------------------------------------------------------------------- #
def test_rank_average_combines_within_day():
    rows = pd.DataFrame({"day": [0, 0, 0, 1, 1], "a": [1, 2, 3, 10, 0], "b": [3, 2, 1, 5, 0]})
    ens = RankAverage("e", [ColumnRanking("a", "a"), ColumnRanking("b", "b")])
    scores = ens.fit(rows, 0).score(rows)
    assert np.allclose(scores[:3], 2 / 3)  # opposite ranks cancel out
    assert scores[3] == 1.0 and scores[4] == 0.5
    with pytest.raises(ValueError):
        RankAverage("e", [ColumnRanking("a", "a")])


def test_graph_evaluation_end_to_end(ingested, tmp_path):
    paths, results = run_graph_evaluation(
        _settings(), ingested, tmp_path / "features", tmp_path / "graph", tmp_path / "out"
    )
    assert all(p.is_file() for p in paths.values())
    assert set(MAIN_METHODS) <= set(results["methods"])
    assert results["comparisons"]["best_on_validation"] in MAIN_METHODS
    summary = json.loads(paths["summary"].read_text())
    assert set(summary["main_methods"]) == set(MAIN_METHODS)
    names = [d.name for d in graph_detectors()]
    assert len(names) == len(set(names))
    # The planted attacks are easy: the link-anomaly detector finds them.
    assert results["methods"]["graph_link_anomaly"]["test"]["pr_auc"]["mean"] > 0.5


def test_ensure_graph_reuses_and_rebuilds(ingested, tmp_path):
    cfg = GraphConfig()
    path = ensure_graph(ingested, tmp_path, 0, 2, "users_only", cfg)
    mtime = path.stat().st_mtime_ns
    assert ensure_graph(ingested, tmp_path, 0, 2, "users_only", cfg).stat().st_mtime_ns == mtime
    ensure_graph(ingested, tmp_path, 0, 2, "users_only", GraphConfig(hub_share=0.05))
    manifest = json.loads((tmp_path / GRAPH_MANIFEST).read_text())
    assert manifest["graph_config"]["hub_share"] == 0.05
    assert set(GRAPH_FEATURES) <= set(pd.read_parquet(path).columns)


def test_graph_commands(ingested, tmp_path, monkeypatch):
    result = runner.invoke(app, ["graph-evaluate", "--synthetic", "--output-dir", str(tmp_path)])
    assert result.exit_code == 0, result.output
    assert (tmp_path / "comparison.md").is_file()
    result = runner.invoke(app, ["attack-paths", "--synthetic", "--output-dir", str(tmp_path)])
    assert result.exit_code == 0, result.output
    assert (tmp_path / "attack_paths.md").is_file()
    monkeypatch.setenv("SENTINELGRAPH_EVALUATION__SPLITS", json.dumps(SYNTHETIC_SPLITS))
    result = runner.invoke(
        app,
        ["build-graph", "--parquet-dir", str(ingested), "--graph-dir", str(tmp_path / "g")],
    )
    assert result.exit_code == 0, result.output
    assert (tmp_path / "g" / GRAPH_MANIFEST).is_file()
    missing = runner.invoke(app, ["build-graph", "--parquet-dir", str(tmp_path / "none")])
    assert missing.exit_code == 1
