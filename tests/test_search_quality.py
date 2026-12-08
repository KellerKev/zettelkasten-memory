"""Ranking weights, link rules, reranking and incremental TF-IDF."""

from __future__ import annotations

import json
import threading
import time
from http.server import BaseHTTPRequestHandler, HTTPServer

import numpy as np
import pytest

from zettelkasten_memory import ZettelMemory
from zettelkasten_memory.backends import TfidfBackend
from zettelkasten_memory.core import Ranking
from zettelkasten_memory.rerank import HTTPReranker, get_reranker

# ------------------------------------------------------------------
# ranking
# ------------------------------------------------------------------


def test_ranking_adjustment_matches_the_documented_formula():
    r = Ranking(
        importance_weight=0.25,
        recency_weight=0.1,
        recency_scale_days=7.0,
        connection_weight=0.2,
        connection_cap=10,
    )
    # importance 0.9 -> 0.25*0.8 ; 7 days -> recency 0.5 -> 0.1*0 ; 25 links -> 0.2*1
    assert r.adjustment(0.9, 7.0, 25) == pytest.approx(0.2 + 0.0 + 0.2)
    off = Ranking(importance_weight=0, recency_weight=0, connection_weight=0)
    assert off.adjustment(0.1, 400.0, 99) == 0.0
    assert Ranking() == Ranking(0.25, 0.1, 7.0, 0.0, 10)  # the measured defaults


def test_importance_moves_a_memory_by_a_fraction_of_the_spread():
    """Importance breaks near-ties but cannot lift a clearly weaker match."""
    mem = ZettelMemory()
    strong = mem.add("postgres connection pool size is 20 per service", importance=0.0)
    mem.add("postgres connection pool", importance=1.0)
    for i in range(10):
        mem.add(f"unrelated note {i} about grafana dashboards")
    assert mem.search("postgres connection pool size per service")[0].zettel.id == strong.id
    tie_a = mem.add("deploy window is friday", importance=0.2)
    tie_b = mem.add("deploy window is friday", importance=0.9)
    top = mem.search("deploy window friday", limit=2)
    assert top[0].zettel.id == tie_b.id and top[1].zettel.id == tie_a.id


def test_weights_off_rank_by_relevance_alone():
    flat = Ranking(importance_weight=0, recency_weight=0, connection_weight=0)
    mem = ZettelMemory(ranking=flat)
    strong = mem.add("postgres connection pool size is 20", importance=0.1)
    mem.add("postgres is the database", importance=1.0)
    assert mem.search("postgres connection pool size")[0].zettel.id == strong.id


def test_ranking_and_link_settings_persist(tmp_path):
    r = Ranking(importance_weight=0.4, recency_weight=0.2, connection_weight=0.0)
    mem = ZettelMemory(
        ranking=r, connection_threshold=None, link_z=2.0, max_links=5, rerank_depth=17
    )
    mem.add("x")
    mem.save(tmp_path / "s.json")
    loaded = ZettelMemory.load(tmp_path / "s.json")
    assert loaded.ranking == r and loaded.max_links == 5 and loaded.link_z == 2.0
    assert loaded.connection_threshold is None and loaded.rerank_depth == 17


# ------------------------------------------------------------------
# linking
# ------------------------------------------------------------------


def test_max_links_caps_fan_out():
    mem = ZettelMemory(connection_threshold=0.01, max_links=3)
    for i in range(12):
        mem.add(f"deploy pipeline step {i} uses the deploy pipeline runner")
    z = mem.add("deploy pipeline runner configuration")
    assert len(z.connections) == 3


def test_auto_links_only_unusually_similar_memories():
    mem = ZettelMemory(connection_threshold=None, link_z=2.0, max_links=10)
    topics = [
        "billing invoices",
        "kubernetes pods",
        "react components",
        "postgres indexes",
        "oauth tokens",
        "terraform modules",
        "kafka topics",
        "grafana dashboards",
    ]
    for i in range(40):
        t = topics[i % len(topics)]
        mem.add(f"note {i} about {t} and how {t} work in our setup")
    z = mem.add("how kafka topics work and kafka topics retention")
    assert z.connections, "nothing linked"
    linked = [mem._zettels[c].content for c in z.connections]
    assert all("kafka" in c for c in linked), linked


def test_small_namespaces_use_the_backends_fixed_cut():
    """Below AUTO_LINK_MIN_MEMORIES a mean/std means little: the backend's
    fixed link_threshold (TF-IDF 0.25) decides."""
    mem = ZettelMemory(connection_threshold=None)
    a = mem.add("kafka topics retention")
    b = mem.add("kafka topics retention policy")
    c = mem.add("grafana dashboards for billing")
    assert a.id in b.connections and not c.connections


def test_defaults_are_the_measured_ones():
    mem = ZettelMemory()
    assert mem.connection_threshold is None and mem.max_links == 10 and mem.link_z == 2.0
    assert mem.ranking.connection_weight == 0.0
    from zettelkasten_memory.backends import HybridBackend

    h = HybridBackend(embed_fn=lambda t: np.ones((len(t), 4)))
    assert (h.tfidf_weight, h.rrf_k) == (0.5, 10)


def test_old_stores_get_the_new_link_rule(tmp_path):
    p = tmp_path / "old.json"
    p.write_text(
        json.dumps(
            {
                "version": 2,
                "zettels": [],
                "config": {"max_zettels": 5000, "connection_threshold": 0.25},
            }
        )
    )
    mem = ZettelMemory.load(p)
    assert mem.connection_threshold is None and mem.max_links == 10
    # a store saved with explicit settings keeps them
    ZettelMemory(connection_threshold=0.4, max_links=None).save(tmp_path / "new.json")
    kept = ZettelMemory.load(tmp_path / "new.json")
    assert kept.connection_threshold == 0.4 and kept.max_links is None


# ------------------------------------------------------------------
# reranking
# ------------------------------------------------------------------


class KeywordReranker:
    """Scores 1.0 for texts containing a marker word: lets a test see that the
    reranker, not the first stage, decided the order."""

    def __init__(self, marker: str):
        self.marker = marker
        self.calls: list[tuple[str, list[str]]] = []

    def rerank(self, query, texts):
        self.calls.append((query, list(texts)))
        return [1.0 if self.marker in t else 0.01 for t in texts]


def test_reranker_reorders_the_top_candidates():
    rr = KeywordReranker("GOLD")
    flat = Ranking(importance_weight=0, recency_weight=0, connection_weight=0)
    mem = ZettelMemory(reranker=rr, rerank_depth=20, ranking=flat)
    for i in range(8):
        mem.add(f"the release checklist item {i} for the release")
    gold = mem.add("GOLD release notes owner")
    res = mem.search("release checklist release", limit=3)
    assert res[0].zettel.id == gold.id and res[0].score == pytest.approx(1.0)
    assert len(rr.calls) == 1 and len(rr.calls[0][1]) == 9

    # only the top rerank_depth first-stage candidates are rescored
    rr.calls.clear()
    mem.rerank_depth = 3
    mem.search("release checklist release", limit=3)
    assert len(rr.calls[0][1]) == 3


def test_reranker_respects_filters_and_failures_fall_back():
    class Broken:
        def rerank(self, query, texts):
            raise RuntimeError("down")

    mem = ZettelMemory(reranker=Broken())
    old = mem.add("standup at 9")
    new = mem.supersede(old.id, "standup at 10")
    res = mem.search("standup")  # reranker fails: first-stage order, still filtered
    assert [r.zettel.id for r in res] == [new.id]

    rr = KeywordReranker("9")
    mem.reranker = rr
    assert [r.zettel.id for r in mem.search("standup")] == [new.id]  # superseded never reranked
    assert all("standup at 9" not in t for _, texts in rr.calls for t in texts)


class _FakeRerankAPI(BaseHTTPRequestHandler):
    style = "results"
    seen: list = []

    def do_POST(self):  # noqa: N802
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        _FakeRerankAPI.seen.append((self.path, dict(self.headers), body))
        docs = body["documents"]
        if _FakeRerankAPI.style == "logits":  # llama.cpp returns raw logits
            items = [
                {"index": i, "relevance_score": 6.0 if "cat" in d else -6.0}
                for i, d in enumerate(docs)
            ]
        else:
            items = [
                {"index": i, "relevance_score": 0.9 if "cat" in d else 0.1}
                for i, d in enumerate(docs)
            ]
        out = {_FakeRerankAPI.style if _FakeRerankAPI.style == "data" else "results": items[::-1]}
        data = json.dumps(out).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, *a):
        pass


@pytest.fixture()
def rerank_api():
    srv = HTTPServer(("127.0.0.1", 0), _FakeRerankAPI)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    _FakeRerankAPI.seen = []
    yield f"http://127.0.0.1:{srv.server_address[1]}/v1"
    srv.shutdown()


@pytest.mark.parametrize("style", ["results", "data", "logits"])
def test_http_reranker_dialects(rerank_api, style, monkeypatch):
    _FakeRerankAPI.style = style
    monkeypatch.setenv("TEST_RERANK_KEY", "sekret")
    rr = HTTPReranker(rerank_api, "m1", api_key_env="TEST_RERANK_KEY")
    scores = rr.rerank("pets", ["a dog", "a cat", "a fish"])
    assert scores[1] > 0.85 and scores[0] < 0.15 and scores[2] < 0.15
    path, headers, body = _FakeRerankAPI.seen[-1]
    assert path == "/v1/rerank" and body == {
        "query": "pets",
        "documents": ["a dog", "a cat", "a fish"],
        "model": "m1",
    }
    assert headers["Authorization"] == "Bearer sekret"


def test_get_reranker_presets_and_missing_key(monkeypatch):
    monkeypatch.delenv("COHERE_API_KEY", raising=False)
    rr = get_reranker("cohere")
    assert rr.url == "https://api.cohere.com/v2/rerank" and rr.model == "rerank-v3.5"
    with pytest.raises(RuntimeError, match="COHERE_API_KEY"):
        rr.rerank("q", ["d"])
    assert get_reranker("llamacpp", base_url="http://h:1/v1").url == "http://h:1/v1/rerank"
    with pytest.raises(ValueError):
        get_reranker("nope")


# ------------------------------------------------------------------
# incremental TF-IDF
# ------------------------------------------------------------------


def test_tfidf_adds_without_refitting_every_time():
    b = TfidfBackend()
    mem = ZettelMemory(backend=b)
    for i in range(100):
        mem.add(f"memory {i} about subject{i % 7} and detail{i}")
    fits = []
    real = b._vectorizer.fit_transform

    def counting(texts):
        fits.append(len(texts))
        return real(texts)

    b._vectorizer.fit_transform = counting
    for i in range(30):
        mem.add(f"later memory {i} about subject{i % 7}")
    # growth-based: about one refit per 10% growth, not one per add
    assert len(fits) <= 4, fits
    assert set(b.indexed_ids()) == set(mem._zettels)
    # a word first seen after the last fit is still found (keyword fallback)
    z = mem.add("the vault token is QX7741")
    assert mem.search("QX7741")[0].zettel.id == z.id
