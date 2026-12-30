"""Phase 8: ATT&CK ingest, retrieval, query construction and evaluation.

The dense and reranking paths run here with small stand-in models (a hashed
bag of words and a term-overlap scorer), so FAISS, fusion and reranking are
tested without downloading sentence-transformers weights. The real models
are exercised by the CI step that installs the rag extra.
"""

import json
import re
import zlib
from pathlib import Path

import numpy as np
import pytest
import yaml
from typer.testing import CliRunner

from sentinelgraph.attack.bm25 import BM25, stem, tokenize
from sentinelgraph.attack.corpus import (
    build_chunks,
    corpus_hash,
    ingest_attack,
    load_corpus,
)
from sentinelgraph.attack.evaluate import (
    check_gold_ids,
    load_gold,
    matches,
    pair_metrics,
    run_attack_evaluation,
)
from sentinelgraph.attack.query import (
    FEATURE_PHRASES,
    Evidence,
    build_query,
    evidence_from_events,
)
from sentinelgraph.attack.retriever import AttackRetriever, order_by, rrf
from sentinelgraph.attack.stix import clean_text, load_bundle, parse_bundle
from sentinelgraph.cli import app
from sentinelgraph.config.settings import PROJECT_ROOT, AttackConfig, load_settings
from sentinelgraph.features.daily import FEATURE_COLUMNS

FIXTURE = Path(__file__).parent / "fixtures" / "attack_mini.json"
GOLD = PROJECT_ROOT / "eval" / "attack_gold.yaml"
runner = CliRunner()


def _json(output: str) -> dict:
    """The JSON object in CLI output (log lines may come before it)."""
    return json.loads(output[output.index("{") : output.rindex("}") + 1])


class HashEmbedder:
    """Hashed bag of stemmed words, L2-normalised: a deterministic stand-in."""

    name = "hash-embedder"

    def __init__(self, dim: int = 512) -> None:
        self.dim = dim
        self.calls = 0

    def encode(self, texts: list[str]) -> np.ndarray:
        self.calls += 1
        out = np.zeros((len(texts), self.dim), dtype=np.float32)
        for i, text in enumerate(texts):
            for token in tokenize(text):
                out[i, zlib.crc32(token.encode()) % self.dim] += 1
        norms = np.linalg.norm(out, axis=1, keepdims=True)
        return out / np.where(norms == 0, 1, norms)


class OverlapReranker:
    """Share of query terms present in the text."""

    name = "overlap-reranker"

    def score(self, query: str, texts: list[str]) -> np.ndarray:
        q = set(tokenize(query))
        return np.array([len(q & set(tokenize(t))) / max(len(q), 1) for t in texts])


@pytest.fixture(scope="module")
def corpus_dir(tmp_path_factory: pytest.TempPathFactory) -> Path:
    out = tmp_path_factory.mktemp("attack")
    ingest_attack(AttackConfig(chunk_words=30, chunk_overlap=10), out, FIXTURE)
    return out


@pytest.fixture(scope="module")
def retriever(corpus_dir: Path) -> AttackRetriever:
    pytest.importorskip("faiss")
    return AttackRetriever(
        load_corpus(corpus_dir),
        AttackConfig(rerank_candidates=5),
        embedder=HashEmbedder(),
        reranker=OverlapReranker(),
        cache_dir=corpus_dir / "embeddings",
    )


def test_clean_text_drops_citations_links_and_tags():
    raw = "Use [Valid Accounts](https://x/T1078) on <code>C$</code>.(Citation: Foo 2020)\n\n  Next "
    assert clean_text(raw) == "Use Valid Accounts on C$.\nNext"


def test_parse_bundle_keeps_current_techniques_with_detection():
    techniques = {t.technique_id: t for t in parse_bundle(load_bundle(FIXTURE))}
    assert "T9999" not in techniques and "T9998" not in techniques  # revoked, deprecated
    smb = techniques["T1021.002"]
    assert smb.full_name == "Remote Services: SMB/Windows Admin Shares"
    assert smb.parent_id == "T1021" and smb.is_subtechnique
    assert smb.tactics == ["Lateral Movement"]
    assert "Citation" not in smb.description and "Valid Accounts" in smb.description
    assert smb.detection[0] == "Detection of lateral movement over admin shares."
    assert smb.data_components == ["Logon Session Creation"]
    assert techniques["T1078"].tactics == ["Defense Evasion", "Persistence", "Initial Access"]


def test_load_bundle_rejects_other_json(tmp_path: Path):
    bad = tmp_path / "x.json"
    bad.write_text(json.dumps({"type": "not-a-bundle"}))
    with pytest.raises(ValueError, match="not a STIX bundle"):
        load_bundle(bad)


def test_chunks_stay_inside_a_technique_and_overlap():
    techniques = parse_bundle(load_bundle(FIXTURE))
    chunks = build_chunks(techniques, words=12, overlap=4)
    for c in chunks:
        assert c.text.startswith(c.technique_id + " ")
        assert c.chunk_id.startswith(c.technique_id + "#")
    smb = [c for c in chunks if c.technique_id == "T1021.002" and c.section == "overview"]
    assert len(smb) > 1
    header = 11  # "T1021.002 Remote Services: ... Platforms: Windows." in words
    first, second = (c.text.split()[header:] for c in smb[:2])
    assert first[-4:] == second[:4]  # 4-word overlap
    assert {c.section for c in chunks if c.technique_id == "T1021.002"} == {"overview", "detection"}
    assert corpus_hash(chunks) == corpus_hash(build_chunks(techniques, words=12, overlap=4))


def test_ingest_writes_manifest_and_checks_sha(corpus_dir: Path, tmp_path: Path):
    manifest = json.loads((corpus_dir / "manifest.json").read_text())
    assert manifest["techniques"] == 9 and manifest["subtechniques"] == 5
    assert manifest["with_detection"] == 1 and manifest["source"] == "attack_mini.json"
    corpus = load_corpus(corpus_dir)
    assert len(corpus.chunks) == manifest["chunks"]
    # A downloaded release whose hash differs from attack.sha256 is refused.
    cfg = AttackConfig(version="0.0", sha256="0" * 64)
    raw = tmp_path / "raw" / "enterprise-attack-0.0.json"
    raw.parent.mkdir()
    raw.write_bytes(FIXTURE.read_bytes())
    with pytest.raises(ValueError, match="SHA-256"):
        ingest_attack(cfg, tmp_path)
    with pytest.raises(FileNotFoundError, match="attack-ingest"):
        load_corpus(tmp_path / "missing")


def test_tokenizer_and_bm25():
    assert stem("logons") == stem("logon") == "logon"
    assert stem("accounts") == "account" and stem("policies") == "policy"
    assert tokenize("The T1021 logons, 4624!") == ["t1021", "logon", "4624"]
    bm25 = BM25(["remote desktop logon", "password spraying failures", "remote shares"])
    s = bm25.scores("remote logons")
    assert s[0] > s[2] > 0 and s[1] == 0
    assert bm25.scores("unknownword").sum() == 0


def test_rrf_and_order_by():
    fused = rrf([np.array([2, 0]), np.array([0, 1])], 3, k=60)
    assert fused[0] == pytest.approx(1 / 62 + 1 / 61)
    assert list(order_by(fused, fused > 0)) == [0, 2, 1]
    assert list(order_by(np.array([1.0, 1.0, 2.0]))) == [2, 0, 1]  # ties by index


def test_search_modes(retriever: AttackRetriever):
    query = "password tried against many different accounts to avoid lockouts"
    for mode in ("bm25", "dense", "hybrid", "hybrid_rerank"):
        hits = retriever.search(query, k=3, mode=mode)
        assert [h.rank for h in hits] == [1, 2, 3]
        assert hits[0].technique_id == "T1110.003", mode
        assert hits[0].snippet.startswith("T1110.003")
    rdp = retriever.search("remote desktop graphical session", k=2, mode="hybrid_rerank")
    assert rdp[0].technique_id == "T1021.001"
    # Fewer reranked candidates than k: the rest keep the fused order.
    many = retriever.search("remote", k=8, mode="hybrid_rerank")
    assert len(many) == 8 and len({h.technique_id for h in many}) == 8
    assert retriever.available_modes == ["bm25", "dense", "hybrid", "hybrid_rerank"]
    with pytest.raises(ValueError, match="Unknown mode"):
        retriever.search(query, mode="magic")


def test_embeddings_are_cached(corpus_dir: Path):
    pytest.importorskip("faiss")
    embedder = HashEmbedder()
    cfg = AttackConfig()
    corpus = load_corpus(corpus_dir)
    AttackRetriever(corpus, cfg, embedder=embedder, cache_dir=corpus_dir / "cache")
    AttackRetriever(corpus, cfg, embedder=embedder, cache_dir=corpus_dir / "cache")
    assert embedder.calls == 1


def test_bm25_only_retriever_refuses_dense_modes(corpus_dir: Path):
    plain = AttackRetriever(load_corpus(corpus_dir), AttackConfig())
    assert plain.available_modes == ["bm25"]
    assert plain.search("brute force failed", k=1, mode="bm25")[0].technique_id == "T1110"
    for mode in ("dense", "hybrid_rerank"):
        with pytest.raises(RuntimeError, match="rag extra"):
            plain.search("x", mode=mode)


def test_every_feature_has_a_phrase_and_no_phrase_names_a_technique():
    assert set(FEATURE_PHRASES) == set(FEATURE_COLUMNS)
    techniques = parse_bundle(load_bundle(FIXTURE))
    names = {t.name.lower() for t in techniques} | {"pass the hash", "kerberoast"}
    everything = build_query(
        Evidence(
            reasons=[(f, "high") for f in FEATURE_PHRASES],
            auth_types=["NTLM", "Kerberos"],
            logon_types=["Network", "RemoteInteractive", "Batch", "NewCredentials"],
            orientations=["TGS", "TGT"],
            account="local",
            path_hops=3,
            success_after_failures=True,
        )
    )
    assert not re.search(r"\bT\d{4}\b", everything)
    for name in names:
        assert name not in everything.lower(), name


def test_build_query():
    q = build_query(
        Evidence(
            reasons=[("first_seen_destinations", "high"), ("failed_events", "low")],
            logon_types=["Network"],
            auth_types=["NTLM"],
            path_hops=4,
            path_hosts=5,
        )
    )
    assert q == (
        "Logons to many remote computers this account never accessed before. Network logon "
        "to a remote computer (logon type 3). NTLM authentication. A chain of 4 logons moving "
        "from computer to computer across 5 hosts."
    )
    assert build_query(Evidence()) == ""
    assert "new remote computer" in build_query(Evidence(path_hops=1))
    with pytest.raises(ValueError, match="Unknown feature"):
        build_query(Evidence(reasons=[("nope", "high")]))
    with pytest.raises(ValueError, match="Unknown logon type"):
        build_query(Evidence(logon_types=["Teleport"]))
    with pytest.raises(ValueError, match="Unknown account kind"):
        build_query(Evidence(account="alien"))


def test_evidence_from_events():
    import pandas as pd

    events = pd.DataFrame(
        {
            "authentication_type": ["NTLM", "NTLM", "Kerberos", "?"],
            "logon_type": ["Network", "Network", "Network", "Service"],
            "authentication_orientation": ["LogOn", "TGS", "TGS", "LogOff"],
            "status": ["Fail", "Fail", "Fail", "Success"],
        }
    )
    e = evidence_from_events([("failed_events", "high")], events, account_type="machine")
    assert e.auth_types == ["NTLM", "Kerberos"] and e.logon_types == ["Network", "Service"]
    assert e.orientations == ["TGS"] and e.account == "machine"
    assert e.success_after_failures
    assert evidence_from_events([], events.iloc[:2], account_type="user").account is None
    assert Evidence.from_dict(e.to_dict()) == e


def test_matching_and_pair_metrics():
    assert matches("T1021.002", "T1021") and matches("T1021", "T1021")
    assert not matches("T1021", "T1021.002") and not matches("T10210", "T1021")
    m = pair_metrics(["T1078", "T1021.001", "T1110"], ["T1021", "T1110.003"], k=2)
    assert m == {"recall": 0.5, "hit": 1.0, "rr": 0.5, "first_rank": 2}
    assert pair_metrics(["T1078"], ["T1110"], k=5)["rr"] == 0.0


def test_gold_set_is_well_formed():
    gold = load_gold(GOLD)
    assert len(gold["pairs"]) == 40
    assert gold["reviewed"] is False  # until the project owner signs it off
    for pair in gold["pairs"]:
        assert build_query(pair["evidence_obj"]), pair["id"]
        assert all(re.fullmatch(r"T\d{4}(\.\d{3})?", e) for e in pair["expected"])
        assert pair["rationale"]


def test_evaluation_end_to_end(corpus_dir: Path, retriever: AttackRetriever, tmp_path: Path):
    gold = {
        "reviewed": False,
        "pairs": [
            {
                "id": "a",
                "pattern": "spray",
                "expected": ["T1110"],
                "evidence": {"reasons": [["failed_events", "high"], ["cross_user_events", "high"]]},
            },
            {
                "id": "b",
                "pattern": "rdp",
                "expected": ["T1021.001"],
                "evidence": {"logon_types": ["RemoteInteractive"]},
            },
        ],
    }
    gold_file = tmp_path / "gold.yaml"
    gold_file.write_text(yaml.safe_dump(gold))
    settings = load_settings()
    summary = run_attack_evaluation(
        settings, corpus_dir, tmp_path / "out", gold_file=gold_file, retriever=retriever
    )
    assert summary["run"]["pairs"] == 2 and summary["run"]["gold_reviewed"] is False
    for mode in summary["modes"]:
        lo, mean, hi = (summary["metrics"][f"{mode}/recall"][i] for i in (1, 0, 2))
        assert 0 <= lo <= mean <= hi <= 1
    assert "hybrid_rerank-bm25/rr" in summary["metrics"]
    md = (tmp_path / "out" / "retrieval.md").read_text()
    assert "draft, awaiting review" in md and "| Hybrid + reranker |" in md
    # Unknown gold technique IDs are refused rather than silently scored as misses.
    gold["pairs"][0]["expected"] = ["T0000"]
    gold_file.write_text(yaml.safe_dump(gold))
    with pytest.raises(ValueError, match="T0000"):
        check_gold_ids(load_gold(gold_file), retriever.corpus)


def test_attack_cli(tmp_path: Path):
    out = tmp_path / "attack"
    result = runner.invoke(
        app, ["attack-ingest", "--source", str(FIXTURE), "--attack-dir", str(out)]
    )
    assert result.exit_code == 0, result.output
    assert _json(result.output)["techniques"] == 9
    result = runner.invoke(
        app,
        [
            "attack-search",
            "many failed logons",
            "--mode",
            "bm25",
            "-k",
            "2",
            "--attack-dir",
            str(out),
        ],
    )
    assert result.exit_code == 0, result.output
    assert "T1110" in result.output and "Query: many failed logons" in result.output
    result = runner.invoke(
        app,
        ["attack-search", "remote desktop", "--mode", "bm25", "--json", "--attack-dir", str(out)],
    )
    assert _json(result.output)["hits"][0]["technique_id"] == "T1021.001"
    # A query or --user/--day, not both and not neither.
    assert runner.invoke(app, ["attack-search", "--attack-dir", str(out)]).exit_code == 2
    assert runner.invoke(app, ["attack-search", "x", "--user", "U1"]).exit_code == 2
    missing = runner.invoke(
        app, ["attack-search", "x", "--mode", "bm25", "--attack-dir", str(tmp_path / "none")]
    )
    assert missing.exit_code == 1 and "attack-ingest" in missing.output
    bad = runner.invoke(
        app,
        [
            "attack-evaluate",
            "--modes",
            "bm25,magic",
            "--attack-dir",
            str(out),
            "--output-dir",
            str(tmp_path / "r"),
        ],
    )
    assert bad.exit_code == 1


def test_attack_search_from_an_alert(tmp_path: Path):
    """--user/--day builds the query from the synthetic attacker's explanation."""
    from sentinelgraph.synthetic import LATE_REDTEAM_USER

    out = tmp_path / "attack"
    assert (
        runner.invoke(
            app, ["attack-ingest", "--source", str(FIXTURE), "--attack-dir", str(out)]
        ).exit_code
        == 0
    )
    result = runner.invoke(
        app,
        [
            "attack-search",
            "--synthetic",
            "--user",
            f"{LATE_REDTEAM_USER}@DOM1",
            "--day",
            "2",
            "--mode",
            "bm25",
            "--attack-dir",
            str(out),
            "--json",
        ],
    )
    assert result.exit_code == 0, result.output
    payload = json.loads(result.output[result.output.index("{") :])
    assert payload["evidence"]["reasons"] and payload["query"]
    assert payload["hits"]


def test_real_models_on_the_fixture(corpus_dir: Path):
    """The configured embedder and reranker (only where the rag extra is installed)."""
    pytest.importorskip("sentence_transformers")
    pytest.importorskip("faiss")
    from sentinelgraph.attack.retriever import build_retriever

    cfg = AttackConfig(rerank_candidates=5)
    retriever = build_retriever(load_corpus(corpus_dir), cfg, corpus_dir)
    assert retriever.available_modes[-1] == "hybrid_rerank"
    query = "one common password tried against many different accounts"
    for mode in ("dense", "hybrid", "hybrid_rerank"):
        assert retriever.search(query, k=1, mode=mode)[0].technique_id == "T1110.003", mode
