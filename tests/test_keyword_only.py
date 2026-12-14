"""Memories the embedding service declines stay searchable by keywords, and
neither a refusal nor a service that is down fails a store or a search."""

from __future__ import annotations

import io
import json
import urllib.error

import numpy as np
import pytest

from zettelkasten_memory import (
    EmbeddingBackend,
    EmbeddingRefused,
    HybridBackend,
    MalgraEmbeddings,
    ZettelMemory,
)

DIM = 64


class Embedder:
    """Bag-of-words vectors; refuses any text naming someone in *private*
    (as a gateway policy keeping notes about people local would), or
    everything while *down*. Counts the texts it is sent."""

    embedder_id = "fake:bow"

    def __init__(self, private=("anna",)):
        self.private = set(private)
        self.down = False
        self.sent: list[str] = []
        self.calls = 0

    def __call__(self, texts):
        self.calls += 1
        if self.down:
            raise ConnectionError("embedding service unreachable")
        self.sent.extend(texts)
        if any(set(t.lower().split()) & self.private for t in texts):
            raise EmbeddingRefused("attested private: no remote model")
        out = np.zeros((len(texts), DIM), dtype=np.float32)
        for i, t in enumerate(texts):
            for w in t.lower().split():
                out[i, hash(w) % DIM] += 1.0
            out[i, -1] += 0.1
        return out


PRIVATE = "anna prefers invoices as pdf by email"
PUBLIC = ["the team deploys releases every tuesday", "backups run nightly at two"]


def _memory(embed, backend=HybridBackend):
    mem = ZettelMemory(backend=backend(embed_fn=embed))
    for text in PUBLIC:
        mem.add(text)
    return mem


def test_a_refused_memory_is_stored_and_found_by_keywords():
    embed = Embedder()
    mem = _memory(embed)
    z = mem.add(PRIVATE)
    assert mem.stats["keyword_only"] == 1
    assert mem.namespace_stats("default")["keyword_only"] == 1
    hits = [r.zettel.id for r in mem.search("invoices pdf")]
    assert z.id in hits
    # the other memories still have vectors and are found by meaning too
    assert [r.zettel.content for r in mem.search("releases deploys")][0] == PUBLIC[0]


def test_a_refused_text_is_not_sent_again():
    embed = Embedder()
    mem = _memory(embed)
    mem.add(PRIVATE)
    sent = embed.sent.count(PRIVATE)
    for _ in range(3):
        mem.search("invoices")
    mem.search(PRIVATE)  # a refused query falls back to keywords
    mem.search(PRIVATE)  # ... and is not asked twice in a row
    assert embed.sent.count(PRIVATE) - sent <= 1


def test_a_rebuild_with_one_refused_memory_embeds_the_rest():
    embed = Embedder()
    mem = _memory(embed)
    mem.add(PRIVATE)
    embed.sent.clear()
    n = mem.reindex()
    assert n == 3
    assert mem.stats["keyword_only"] == 1
    backend = mem._backend._embedding
    assert set(backend.indexed_ids()) == {
        z.id for z in mem._zettels.values() if z.content != PRIVATE
    }
    # one batch, then text by text: the refused memory alone is left out
    assert sorted(embed.sent) == sorted([*PUBLIC, PRIVATE, *PUBLIC, PRIVATE])


def test_reindex_asks_again_after_a_policy_change():
    embed = Embedder()
    mem = _memory(embed)
    mem.add(PRIVATE)
    embed.private = set()  # e.g. a local embedding model was switched on
    mem.reindex()
    assert mem.stats["keyword_only"] == 0
    assert len(mem._backend._embedding.indexed_ids()) == 3


def test_refusals_are_kept_with_the_store(tmp_path):
    embed = Embedder()
    mem = _memory(embed)
    mem.add(PRIVATE)
    path = tmp_path / "mem.json"
    mem.save(path, encrypt=False)

    again = Embedder()
    loaded = ZettelMemory.load(path, embed_fn=again)
    loaded.search("invoices")
    assert loaded.stats["keyword_only"] == 1
    assert PRIVATE not in again.sent

    class Other(Embedder):
        embedder_id = "fake:other"

    other = Other(private=())
    loaded = ZettelMemory.load(path, embed_fn=other)
    loaded.search("invoices")  # another model: everything embedded again
    assert PRIVATE in other.sent
    assert loaded.stats["keyword_only"] == 0


def test_a_changed_text_is_tried_again():
    embed = Embedder()
    backend = EmbeddingBackend(embed_fn=embed)
    backend.build_index(["a"], ["release notes"])
    backend.add(["b"], [PRIVATE])
    assert backend.keyword_only_ids() == ["b"]
    backend.add(["b"], ["invoices as pdf by email"])
    assert backend.keyword_only_ids() == []
    assert set(backend.indexed_ids()) == {"a", "b"}
    backend.remove(["b"])
    assert backend.keyword_only_ids() == []


def test_a_service_that_is_down_fails_neither_store_nor_search():
    embed = Embedder()
    mem = _memory(embed)
    embed.down = True
    z = mem.add("the invoice run moved to friday")
    hits = [r.zettel.id for r in mem.search("invoice friday")]
    assert z.id in hits
    calls = embed.calls
    for _ in range(5):
        mem.search("invoice friday")
    assert embed.calls == calls  # left alone during the cool-down

    embed.down = False
    mem._backend._embedding._down_until = 0.0  # cool-down over
    mem.search("invoice friday")
    assert z.id in mem._backend._embedding.indexed_ids()  # caught up


def test_reindex_still_reports_an_outage():
    embed = Embedder()
    mem = _memory(embed)
    embed.down = True
    with pytest.raises(Exception):
        mem.reindex()


def test_embedding_only_backend_finds_refused_memories_among_other_hits():
    embed = Embedder()
    mem = _memory(embed, backend=EmbeddingBackend)
    z = mem.add(PRIVATE)
    mem.add("invoices are sent on the first of the month")
    hits = [r.zettel.id for r in mem.search("invoices by email")]
    assert z.id in hits


# -- the gateway provider -------------------------------------------------


class _Reply(io.BytesIO):
    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


def _provider(monkeypatch, replies):
    calls = []

    def urlopen(req, timeout=None):
        calls.append(json.loads(req.data))
        r = replies[min(len(calls), len(replies)) - 1]
        if isinstance(r, Exception):
            raise r
        return _Reply(json.dumps(r).encode())

    monkeypatch.setattr("urllib.request.urlopen", urlopen)
    monkeypatch.setattr("time.sleep", lambda s: None)
    return MalgraEmbeddings(base_url="http://gw.test"), calls


def test_gateway_policy_answer_is_a_refusal_and_not_retried(monkeypatch):
    blocked = {"choices": [{"message": {"content": "Blocked:  attested private data\nmay not leave"}}]}
    embed, calls = _provider(monkeypatch, [blocked])
    with pytest.raises(EmbeddingRefused, match="attested private data may not leave"):
        embed(["anna prefers pdf"])
    assert len(calls) == 1


def test_gateway_403_is_a_refusal(monkeypatch):
    err = urllib.error.HTTPError(
        "http://gw.test/v1/embeddings", 403, "Forbidden", {},
        io.BytesIO(b'{"error": {"message": "policy: no remote embedding"}}'),
    )
    embed, calls = _provider(monkeypatch, [err])
    with pytest.raises(EmbeddingRefused, match=r"HTTP 403\): policy: no remote embedding"):
        embed(["x"])
    assert len(calls) == 1


def test_gateway_fault_is_still_retried(monkeypatch):
    err = urllib.error.HTTPError("http://gw.test/v1/embeddings", 502, "Bad Gateway", {}, io.BytesIO(b""))
    ok = {"data": [{"index": 0, "embedding": [1.0, 0.0]}]}
    embed, calls = _provider(monkeypatch, [err, ok])
    assert embed(["x"]).shape == (1, 2)
    assert len(calls) == 2
