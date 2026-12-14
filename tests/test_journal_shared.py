"""The journal and transaction() together: what one process journals, the others see and
nobody's save throws away; and the public graph and bulk-delete API."""

from __future__ import annotations

import os
import subprocess
import sys
import textwrap

import pytest

from zettelkasten_memory import ZettelMemory


def _journaled(path) -> ZettelMemory:
    mem = ZettelMemory.load(path) if path.exists() else ZettelMemory()
    mem.enable_journal(path)
    return mem


def _contents(mem: ZettelMemory) -> set[str]:
    return {z.content for z in mem._zettels.values()}


def test_journaled_transactions_see_each_other_without_rewriting_the_store(tmp_path):
    path = tmp_path / "memory.json"
    ZettelMemory().save(path)
    a, b = _journaled(path), _journaled(path)
    stamp = os.stat(path).st_mtime_ns
    with a.transaction(path):
        a.add("the deploy window is Friday")
    assert os.stat(path).st_mtime_ns == stamp  # in the journal, not a rewrite
    assert not a.has_unsaved_changes
    with b.transaction(path):
        assert "the deploy window is Friday" in _contents(b)  # applied from the journal
        b.add("the release manager is Dana")
    with a.transaction(path):
        assert "the release manager is Dana" in _contents(a)
    assert [r.zettel.content for r in a.search("release manager")][0].endswith("Dana")
    assert _contents(ZettelMemory.load(path)) == _contents(a) == _contents(b)


def test_a_save_takes_in_what_others_journaled(tmp_path):
    """What lost writes before: a save (another process's transaction without a
    journal) wrote its own state and emptied the journal."""
    path = tmp_path / "memory.json"
    ZettelMemory().save(path)
    journaled = _journaled(path)
    plain = ZettelMemory.load(path)
    with journaled.transaction(path):
        journaled.add("journaled by process one")
    with plain.transaction(path):
        plain.add("saved by process two")
    on_disk = ZettelMemory.load(path)
    assert {"journaled by process one", "saved by process two"} <= _contents(on_disk)
    assert (tmp_path / "memory.json.jrnl").read_text() == ""  # folded into the snapshot
    with journaled.transaction(path):  # the store changed: read anew, nothing lost
        assert {"journaled by process one", "saved by process two"} <= _contents(journaled)
        journaled.add("and one more")
    assert len(ZettelMemory.load(path)._zettels) == 3


def test_an_erasure_that_scrubs_the_journal_reaches_the_others(tmp_path):
    path = tmp_path / "memory.json"
    ZettelMemory().save(path)
    a, b = _journaled(path), _journaled(path)
    with a.transaction(path):
        secret = a.add("call Jane on 555-0100")
        a.add("the office is closed Monday")
    with b.transaction(path):
        assert secret.id in b._zettels
    with a.transaction(path):
        assert a.delete(secret.id)
    assert "555-0100" not in (tmp_path / "memory.json.jrnl").read_text()
    with b.transaction(path):
        assert secret.id not in b._zettels
        assert "the office is closed Monday" in _contents(b)


def test_a_large_journal_is_folded_into_the_store(tmp_path):
    path = tmp_path / "memory.json"
    ZettelMemory().save(path)
    mem = _journaled(path)
    mem.journal_compact_bytes = 1
    with mem.transaction(path):
        mem.add("enough to pass one byte")
    assert (tmp_path / "memory.json.jrnl").read_text() == ""
    assert "enough to pass one byte" in _contents(ZettelMemory.load(path))


WORKER = textwrap.dedent("""
    import sys
    from pathlib import Path
    from zettelkasten_memory import ZettelMemory
    path, me, n = Path(sys.argv[1]), sys.argv[2], int(sys.argv[3])
    mem = ZettelMemory.load(path)
    if me != "plain":
        mem.enable_journal(path)
    for i in range(n):
        with mem.transaction(path):
            mem.add(f"memory {i} written by {me}")
    """)


def test_processes_mixing_journal_and_saves_lose_nothing(tmp_path):
    path = tmp_path / "memory.json"
    ZettelMemory().save(path)
    script = tmp_path / "worker.py"
    script.write_text(WORKER)
    env = {k: v for k, v in os.environ.items() if not k.startswith("ZETTEL_MEMORY_")}
    names = ["j1", "j2", "plain"]
    procs = [
        subprocess.Popen([sys.executable, str(script), str(path), name, "25"], env=env)
        for name in names
    ]
    assert all(p.wait(180) == 0 for p in procs)
    final = ZettelMemory.load(path)
    assert _contents(final) == {f"memory {i} written by {n}" for n in names for i in range(25)}


# -- the public graph and bulk-delete API ------------------------------------------------------


def test_graph_data_and_bulk_deletes_are_public():
    mem = ZettelMemory(connection_threshold=0.05)
    a = mem.add("postgres connection pool settings", tags={"db"})
    b = mem.add("postgres connection pool timeouts", tags={"db"})
    other = mem.add("postgres connection pool elsewhere", namespace="team-b")
    nodes, edges = mem.graph_data(max_nodes=10)
    assert {n.id for n in nodes} == {a.id, b.id} and edges == [tuple(sorted((a.id, b.id)))]

    assert mem.delete_many([a.id, other.id]) == 1  # the other namespace's id is skipped
    assert other.id in mem._zettels and a.id not in mem._zettels
    assert mem.delete_many([other.id], namespace="team-b") == 1

    c = mem.add("written by the gateway", recorded_by="key:abc for alice")
    d = mem.add("written by someone else", recorded_by="key:def")
    dry = mem.delete_where(recorded_by="key:abc for alice")
    assert dry["ids"] == [c.id] and c.id in mem._zettels
    done = mem.delete_where(where=lambda z: "someone" in z.content, dry_run=False)
    assert done["deleted"] == 1 and d.id not in mem._zettels
    with pytest.raises(ValueError, match="at least one filter"):
        mem.delete_where(recorded_by="")


def test_has_unsaved_changes(tmp_path):
    path = tmp_path / "memory.json"
    mem = ZettelMemory()
    mem.save(path)
    assert not mem.has_unsaved_changes
    mem.add("not saved yet")
    assert mem.has_unsaved_changes
    mem.save(path)
    mem.enable_journal(path)
    mem.add("in the journal")
    assert not mem.has_unsaved_changes


def test_a_direct_save_keeps_what_others_journaled(tmp_path):
    path = tmp_path / "memory.json"
    ZettelMemory().save(path)
    plain = ZettelMemory.load(path)
    journaled = _journaled(path)
    with journaled.transaction(path):
        journaled.add("journaled meanwhile")
    plain.add("added and saved without a transaction")
    plain.save(path)  # the store file itself is unchanged: no conflict, and no loss
    assert {"journaled meanwhile", "added and saved without a transaction"} <= _contents(
        ZettelMemory.load(path)
    )


def test_a_store_that_is_only_a_journal_is_seen_by_everyone(tmp_path):
    """Nobody has saved the store yet; everything is in its journal."""
    path = tmp_path / "memory.json"
    a = ZettelMemory()
    a.enable_journal(path)
    with a.transaction(path):
        a.add("the first memory, journaled only")
    assert not path.exists()  # still no snapshot
    b = ZettelMemory()
    b.enable_journal(path)
    with b.transaction(path):
        assert "the first memory, journaled only" in _contents(b)
        b.add("the second, from another process")
    with a.transaction(path):
        assert "the second, from another process" in _contents(a)
    loaded = ZettelMemory.load(path)
    assert _contents(loaded) == _contents(a)
    assert loaded.search("second process")[0].zettel.content.startswith("the second")
    # the first save takes the journal in: nothing is lost
    plain = ZettelMemory()
    plain.add("saved directly")
    plain.save(path)
    assert {
        "the first memory, journaled only",
        "the second, from another process",
        "saved directly",
    } <= _contents(ZettelMemory.load(path))
    with a.transaction(path):  # the snapshot appeared: read anew
        assert "saved directly" in _contents(a)


def test_a_missing_store_without_a_journal_is_still_missing(tmp_path):
    with pytest.raises(FileNotFoundError):
        ZettelMemory.load(tmp_path / "nothing.json")
    assert not (tmp_path / "nothing.json.lock").exists()


def test_a_stale_save_cannot_overwrite_the_first_snapshot(tmp_path):
    """Two processes start on a store that is only a journal; one writes the first
    snapshot. The other's save must not replace it with what it last saw."""
    from zettelkasten_memory import StoreConflictError

    path = tmp_path / "memory.json"
    a, b = ZettelMemory(), ZettelMemory()
    a.enable_journal(path)
    b.enable_journal(path)
    with a.transaction(path):
        a.add("from A")
    with b.transaction(path):
        b.add("from B")
        temporary = b.add("temporary")
    with a.transaction(path):
        assert a.delete(temporary.id)
    a.save(path)  # the first snapshot; the journal is folded in and emptied
    with pytest.raises(StoreConflictError):
        b.save(path)  # b still holds "temporary"
    assert _contents(ZettelMemory.load(path)) == {"from A", "from B"}
    with b.transaction(path):  # read anew, then it works as usual
        assert _contents(b) == {"from A", "from B"}
        b.add("from B again")
    assert _contents(ZettelMemory.load(path)) == {"from A", "from B", "from B again"}


def test_a_stale_save_cannot_bring_back_an_erased_memory(tmp_path):
    """An erasure rewrites the journal, not the snapshot: a save from a process that
    still holds the erased memory must not write it back."""
    from zettelkasten_memory import StoreConflictError

    path = tmp_path / "memory.json"
    ZettelMemory().save(path)
    a, b = _journaled(path), _journaled(path)
    with a.transaction(path):
        secret = a.add("call Jane on 555-0100")
        a.add("the office is closed Monday")
    with b.transaction(path):
        assert secret.id in b._zettels
    with a.transaction(path):
        assert a.delete(secret.id)
    with pytest.raises(StoreConflictError):
        b.save(path)
    assert "555-0100" not in path.read_text()
    b.refresh(path)
    assert secret.id not in b._zettels
    b.save(path)
    assert _contents(ZettelMemory.load(path)) == {"the office is closed Monday"}
