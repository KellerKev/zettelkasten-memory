"""Erasure, incremental indexing and concurrent writers.

Uses a deterministic, counting fake embedder (hashed bag of words), so these
tests need no embedding server and can assert exactly how many texts are
embedded.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import os
import subprocess
import sys
import textwrap
import threading
from pathlib import Path

import numpy as np
import pytest

from zettelkasten_memory import ZettelMemory
from zettelkasten_memory.backends import EmbeddingBackend, HybridBackend
from zettelkasten_memory.compression import TurboQuantCompressor
from zettelkasten_memory.storelock import (
    StoreConflictError,
    StoreLockedError,
    atomic_write,
    store_lock,
)

DIM = 64
SRC = str(Path(__file__).resolve().parents[1] / "src")


class CountingEmbed:
    """Hashed bag-of-words embeddings; records every text it embeds."""

    def __init__(self) -> None:
        self.texts: list[str] = []

    def __call__(self, texts: list[str]) -> np.ndarray:
        self.texts.extend(texts)
        out = np.zeros((len(texts), DIM), dtype=np.float32)
        for i, t in enumerate(texts):
            for w in t.lower().split():
                h = int(hashlib.md5(w.encode()).hexdigest(), 16)
                out[i, h % DIM] += 1.0
        return out


def _stored(path: Path) -> dict:
    return json.loads(path.read_text())


# ------------------------------------------------------------------
# incremental indexing
# ------------------------------------------------------------------


def test_adding_a_memory_embeds_only_that_memory():
    embed = CountingEmbed()
    mem = ZettelMemory(backend=EmbeddingBackend(embed_fn=embed))
    for i in range(30):
        mem.add(f"note {i} about topic{i} and shared words")
    # each add embeds its own text once (the auto-link probe's vector is
    # reused for the new row); never the whole store
    embedded_before = len(embed.texts)
    mem.add("one more note about shared words")
    assert embed.texts[embedded_before:] == ["one more note about shared words"]
    assert embedded_before <= 30 + 1
    assert set(mem._backend.indexed_ids()) == set(mem._zettels)


def test_hybrid_embeds_incrementally_too():
    embed = CountingEmbed()
    mem = ZettelMemory(backend=HybridBackend(embed_fn=embed))
    for i in range(20):
        mem.add(f"hybrid note {i} with words")
    before = len(embed.texts)
    mem.add("another hybrid note")
    assert len(embed.texts) - before == 1
    assert set(mem._backend.indexed_ids()) == set(mem._zettels)


def test_compressed_index_grows_and_shrinks_row_by_row(tmp_path):
    embed = CountingEmbed()
    backend = EmbeddingBackend(embed_fn=embed, compressor=TurboQuantCompressor())
    mem = ZettelMemory(backend=backend)
    ids = [mem.add(f"compressed note {i} words").id for i in range(10)]
    assert backend._compressed.n_vectors == len(backend.indexed_ids()) == 10
    mem.delete(ids[3])
    assert backend._compressed.n_vectors == 9 and ids[3] not in backend.indexed_ids()

    path = tmp_path / "c.json"
    mem.save(path)
    loaded = ZettelMemory.load(path, embed_fn=embed)
    b2 = loaded._backend
    assert b2._vectors is None and b2._compressed.n_vectors == 9  # compressed only
    # after a reload, auto-linking works from the compressed codes (it used to
    # return nothing), and a new memory is appended without re-embedding all
    before = len(embed.texts)
    z = loaded.add("compressed note 1 words")
    assert len(embed.texts) - before == 1
    assert z.connections, "no auto-links on a reloaded compressed store"
    assert b2._compressed.n_vectors == 10


def test_journal_replay_embeds_only_the_replayed_memories(tmp_path):
    embed = CountingEmbed()
    path = tmp_path / "j.json"
    mem = ZettelMemory(backend=EmbeddingBackend(embed_fn=embed))
    for i in range(10):
        mem.add(f"snapshot note {i}")
    mem.save(path)
    mem.enable_journal(path)
    mem.add("journaled one")
    mem.add("journaled two")
    # crash: no save. Reload replays the journal.
    embed.texts.clear()
    loaded = ZettelMemory.load(path, embed_fn=embed)
    assert len(loaded._zettels) == 12
    assert sorted(embed.texts) == ["journaled one", "journaled two"]
    assert set(loaded._backend.indexed_ids()) == set(loaded._zettels)


@pytest.mark.parametrize("index", ["flat", "hnsw"])
def test_faiss_add_and_remove_without_reembedding(tmp_path, index):
    pytest.importorskip("faiss")
    from zettelkasten_memory.backends import FaissBackend

    embed = CountingEmbed()
    mem = ZettelMemory(backend=FaissBackend(embed_fn=embed, index=index))
    ids = [mem.add(f"faiss note {i} words").id for i in range(8)]
    before = len(embed.texts)
    mem.delete(ids[0])
    assert len(embed.texts) == before  # removal re-embeds nothing
    assert mem._backend._index.ntotal == 7 and ids[0] not in mem._backend.indexed_ids()
    path = tmp_path / "f.json"
    mem.save(path)
    assert ids[0] not in _stored(path)["backend"]["id_order"]
    loaded = ZettelMemory.load(path, embed_fn=embed)
    assert loaded._backend._index.ntotal == 7
    assert loaded.search("faiss note 3 words", limit=1)[0].zettel.id == ids[3]


# ------------------------------------------------------------------
# erasure
# ------------------------------------------------------------------


def test_deleted_memory_vector_never_reaches_disk(tmp_path):
    embed = CountingEmbed()
    mem = ZettelMemory(backend=EmbeddingBackend(embed_fn=embed))
    keep = mem.add("keep this one").id
    gone = mem.add("erase this one").id
    mem.search("anything")  # index built
    mem.delete(gone)
    path = tmp_path / "e.json"
    mem.save(path)
    data = _stored(path)
    assert data["backend"]["id_order"] == [keep]
    assert data["backend"]["vectors_shape"][0] == 1
    assert "erase this one" not in path.read_text()


def test_vectors_of_deleted_memories_are_dropped_even_when_index_is_stale(tmp_path):
    embed = CountingEmbed()
    mem = ZettelMemory(backend=EmbeddingBackend(embed_fn=embed))
    a = mem.add("first memory").id
    b = mem.add("second memory").id
    mem.search("memory")
    mem._backend.needs_rebuild = True  # e.g. a failed embedding call
    mem.delete(b)
    path = tmp_path / "s.json"
    mem.save(path)
    assert b not in _stored(path)["backend"]["id_order"]
    loaded = ZettelMemory.load(path, embed_fn=embed)
    assert b not in loaded._backend.indexed_ids()
    assert a in loaded._zettels


def test_delete_scrubs_the_journal(tmp_path):
    path = tmp_path / "jr.json"
    mem = ZettelMemory()
    mem.add("snapshot note")
    mem.save(path)
    mem.enable_journal(path)
    secret = mem.add("Alice's private medical note").id
    mem.add("unrelated note about deploys")
    journal = Path(str(path) + ".jrnl")
    assert "medical" in journal.read_text()
    mem.delete(secret)
    text = journal.read_text()
    assert "medical" not in text and "deploys" in text
    # replay still reconstructs the right state
    loaded = ZettelMemory.load(path)
    assert secret not in loaded._zettels and len(loaded._zettels) == 2


def test_delete_where_by_author_contains_and_tags():
    mem = ZettelMemory()
    a1 = mem.add("anna likes dark mode", metadata={"author": "u-anna"}).id
    a2 = mem.add("anna's deploy checklist", metadata={"author": "u-anna"}, tags={"ops"}).id
    b1 = mem.add("ben mentions anna in a review", metadata={"author": "u-ben"}).id
    b2 = mem.add("ben's unrelated note", metadata={"author": "u-ben"}).id
    other = mem.add("anna in another namespace", namespace="elsewhere").id

    with pytest.raises(ValueError):
        mem.delete_where()
    with pytest.raises(ValueError):  # empty filters are no filters
        mem.delete_where(contains="", author="", dry_run=False)
    assert mem.delete_where(contains="author")["matched"] == 0  # keys are not mentions

    dry = mem.delete_where(author="u-anna")
    assert dry["dry_run"] and dry["deleted"] == 0 and set(dry["ids"]) == {a1, a2}
    assert a1 in mem._zettels

    assert set(mem.delete_where(author="u-anna", tags={"ops"})["ids"]) == {a2}

    res = mem.delete_where(contains="ANNA", dry_run=False)
    assert res["deleted"] == 3 and set(res["ids"]) == {a1, a2, b1}
    assert set(mem._zettels) == {b2, other}  # other namespace untouched
    for z in mem._zettels.values():  # no dangling links
        assert not (z.connections & {a1, a2, b1})
    assert set(mem._backend.indexed_ids()) <= set(mem._zettels)


def test_delete_where_matches_camouflaged_pii():
    pytest.importorskip("cryptography")
    from zettelkasten_memory.camouflage import CamouflageCodec

    codec = CamouflageCodec(key=os.urandom(64))
    mem = ZettelMemory(camouflage=codec)
    zid = mem.add("contact anna at anna@example.com about the invoice").id
    mem.add("contact ben at ben@example.com")
    stored = mem._zettels[zid].content
    assert "anna@example.com" not in stored  # tokenized at rest
    res = mem.delete_where(contains="anna@example.com", dry_run=False)
    assert res["ids"] == [zid]


def test_erase_tool_over_mcp(tmp_path):
    pytest.importorskip("mcp")
    from zettelkasten_memory.adapters.mcp_server import create_mcp_server

    path = str(tmp_path / "mcp.json")
    server = create_mcp_server(persist_path=path)

    async def call(name, args=None):
        result = await server.call_tool(name, args or {})
        content = result[0] if isinstance(result, tuple) else result
        return json.loads(content[0].text)

    async def run():
        await call(
            "memory_store", {"content": "carol prefers tabs", "metadata": {"author": "carol"}}
        )
        await call("memory_store", {"content": "dave prefers spaces"})
        dry = await call("memory_erase", {"contains": "carol"})
        assert dry["dry_run"] and dry["matched"] == 1
        done = await call("memory_erase", {"written_by": "carol", "dry_run": False})
        assert done["deleted"] == 1
        assert "error" in await call("memory_erase", {})

    asyncio.run(run())
    assert "carol" not in Path(path).read_text()


# ------------------------------------------------------------------
# concurrent writers
# ------------------------------------------------------------------


def test_save_refuses_to_overwrite_another_writers_change(tmp_path):
    path = tmp_path / "shared.json"
    ZettelMemory().save(path)
    a = ZettelMemory.load(path)
    b = ZettelMemory.load(path)
    a.add("written by a")
    a.save(path)
    b.add("written by b")
    with pytest.raises(StoreConflictError):
        b.save(path)
    b.save(path, force=True)  # explicit overwrite still possible


def test_transactions_let_two_instances_share_a_store(tmp_path):
    path = tmp_path / "shared.json"
    a, b = ZettelMemory(), ZettelMemory()
    with a.transaction(path):
        a.add("from a, first")
    with b.transaction(path):
        b.add("from b")
    with a.transaction(path):
        a.add("from a, second")
    contents = {z.content for z in ZettelMemory.load(path)._zettels.values()}
    assert contents == {"from a, first", "from b", "from a, second"}


def test_refresh_refuses_to_drop_unsaved_changes(tmp_path):
    path = tmp_path / "r.json"
    ZettelMemory().save(path)
    a = ZettelMemory.load(path)
    b = ZettelMemory.load(path)
    with b.transaction(path):
        b.add("b wrote this")
    a.add("unsaved in a")
    with pytest.raises(StoreConflictError):
        a.refresh(path)


def test_threads_sharing_one_instance_keep_store_and_index_consistent():
    embed = CountingEmbed()
    mem = ZettelMemory(backend=EmbeddingBackend(embed_fn=embed))
    errors: list[Exception] = []

    def worker(n: int) -> None:
        try:
            for i in range(15):
                z = mem.add(f"thread {n} note {i}")
                mem.search(f"thread {n}")
                if i % 5 == 0:
                    mem.delete(z.id)
        except Exception as exc:  # pragma: no cover - surfaced below
            errors.append(exc)

    threads = [threading.Thread(target=worker, args=(n,)) for n in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert not errors
    assert len(mem._zettels) == 8 * 12
    assert set(mem._backend.indexed_ids()) == set(mem._zettels)


_WRITER = textwrap.dedent("""
    import sys
    sys.path.insert(0, {src!r})
    from zettelkasten_memory import ZettelMemory
    mem = ZettelMemory()
    for i in range({n}):
        with mem.transaction({path!r}):
            mem.add("process {who} note %d" % i)
    """)


def test_processes_writing_at_once_lose_nothing(tmp_path):
    path = str(tmp_path / "multi.json")
    procs = [
        subprocess.Popen(
            [sys.executable, "-c", _WRITER.format(src=SRC, n=10, path=path, who=w)],
            env={**os.environ, "PYTHONPATH": SRC},
        )
        for w in range(4)
    ]
    for p in procs:
        assert p.wait(timeout=120) == 0
    contents = [z.content for z in ZettelMemory.load(path)._zettels.values()]
    assert len(contents) == 40 and len(set(contents)) == 40


def test_a_held_lock_times_out_with_store_locked_error(tmp_path):
    path = tmp_path / "held.json"
    holder = subprocess.Popen(
        [
            sys.executable,
            "-c",
            textwrap.dedent(f"""
                import sys, time
                sys.path.insert(0, {SRC!r})
                from zettelkasten_memory.storelock import store_lock
                with store_lock({str(path)!r}):
                    print("held", flush=True)
                    time.sleep(30)
                """),
        ],
        stdout=subprocess.PIPE,
        text=True,
    )
    try:
        assert holder.stdout.readline().strip() == "held"
        with pytest.raises(StoreLockedError):
            ZettelMemory().save(path, timeout=0.3)
    finally:
        holder.kill()
        holder.wait()
    ZettelMemory().save(path, timeout=5)  # free again once the holder is gone


def test_lock_is_reentrant_within_a_process(tmp_path):
    path = tmp_path / "re.json"
    with store_lock(path):
        with store_lock(path, timeout=0.1):
            ZettelMemory().save(path, timeout=0.1)


def test_atomic_write_leaves_no_temp_files_and_is_private(tmp_path):
    target = tmp_path / "out.json"
    atomic_write(target, b"one")
    atomic_write(target, b"two")
    assert target.read_bytes() == b"two"
    assert [p.name for p in tmp_path.iterdir()] == ["out.json"]
    if os.name == "posix":
        assert (target.stat().st_mode & 0o777) == 0o600


# ------------------------------------------------------------------
# async wrapper
# ------------------------------------------------------------------


def test_aadd_forwards_content_type_and_search_text():
    mem = ZettelMemory()
    z = asyncio.run(mem.aadd("/img/cat.png", content_type="image", search_text="a cat on a sofa"))
    assert z.content_type == "image" and z.search_text == "a cat on a sofa"
    assert mem.search("cat sofa", limit=1)[0].zettel.id == z.id
