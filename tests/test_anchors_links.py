"""Anchors (where in code a memory is about), searches over several namespaces,
the where= filter, and links made on purpose."""

from __future__ import annotations

import pytest

from zettelkasten_memory import ZettelMemory


def _mem(**kw) -> ZettelMemory:
    kw.setdefault("max_zettels", 100)
    kw.setdefault("connection_threshold", 0.99)  # no automatic links unless a test wants them
    return ZettelMemory(**kw)


ANCHOR = {"repo": "kellerkev/zettel", "path": "src/a.py", "symbol": "f", "commit": "abc"}


def test_anchors_round_trip_through_save_and_journal(tmp_path):
    path = tmp_path / "m.json"
    mem = _mem()
    z = mem.add("f parses the header", anchors=[ANCHOR])
    plain = mem.add("no code here")
    mem.save(path)
    again = ZettelMemory.load(path)
    assert again.get(z.id).anchors == [ANCHOR]
    assert again.get(plain.id).anchors == []
    assert "anchors" not in plain.to_dict()  # stores stay compact

    again.enable_journal(path)
    j = again.add("g too", anchors=[{"path": "src/b.py", "lines": 3}])
    replay = ZettelMemory.load(path)
    replay.enable_journal(path)
    assert replay.get(j.id).anchors == [{"path": "src/b.py", "lines": "3"}]


@pytest.mark.parametrize(
    "bad",
    [
        "src/a.py",
        [{"symbol": "f"}],  # no path or repo
        [{"path": "a", "colour": "red"}],
        [{"path": "x" * 2000}],
        [{"path": "a"}] * 33,
        ["a"],
    ],
)
def test_bad_anchors_are_refused(bad):
    with pytest.raises(ValueError):
        _mem().add("x", anchors=bad)


def test_supersede_keeps_or_replaces_anchors():
    mem = _mem()
    old = mem.add("f returns a list", anchors=[ANCHOR])
    new = mem.supersede(old.id, "f returns a tuple", anchors=[dict(ANCHOR, commit="def")])
    assert new.anchors[0]["commit"] == "def"


def test_search_over_several_namespaces():
    mem = _mem()
    mem.add("the build uses pixi environments", namespace="repo:a")
    mem.add("kevin prefers pixi over conda", namespace="global")
    mem.add("pixi lock files are committed", namespace="repo:b")
    both = mem.search("pixi", namespace=["repo:a", "global"], limit=10)
    assert {r.zettel.namespace for r in both} == {"repo:a", "global"}
    assert {r.zettel.namespace for r in mem.search("pixi", namespace=("repo:b",))} == {"repo:b"}
    # the keyword fallback honours the same scope
    kw = mem._keyword_search("pixi", 10, namespace=["global"])
    assert {r.zettel.namespace for r in kw} == {"global"}
    with pytest.raises(ValueError):
        mem.search("pixi", namespace=[])
    ctx = mem.get_context("pixi", namespace={"repo:a", "global"})
    assert "namespace=repo:b" not in ctx and "namespace=global" in ctx
    nodes, _ = mem.graph_data(namespace=["repo:a", "repo:b"])
    assert {n.namespace for n in nodes} == {"repo:a", "repo:b"}


def test_where_filters_search_and_context():
    mem = _mem()
    mem.add("the parser handles tabs", anchors=[ANCHOR])
    mem.add("the parser handles spaces")
    only = mem.search("parser handles", where=lambda z: bool(z.anchors))
    assert [r.zettel.anchors for r in only] == [[ANCHOR]]
    assert "spaces" not in mem.get_context("parser handles", where=lambda z: bool(z.anchors))


def test_link_on_purpose(tmp_path):
    path = tmp_path / "m.json"
    mem = _mem()
    mem.enable_journal(path)
    a = mem.add("we chose sqlite for the code index")
    b = mem.add("the json store is capped at twenty thousand notes")
    other = mem.add("elsewhere", namespace="x")
    mem.save(path)
    v = mem._version
    assert mem.link(a.id, b.id)
    assert mem._version == v + 1
    assert b.id in mem.get(a.id).connections and a.id in mem.get(b.id).connections
    assert mem.link(a.id, b.id) and mem._version == v + 1  # already linked: no change
    assert not mem.link(a.id, other.id, namespace=None)  # never across namespaces
    assert not mem.link(a.id, b.id, namespace="x")
    assert not mem.link(a.id, a.id) and not mem.link(a.id, "nope")
    # the link is in the journal, so a load sees it without another save
    seen = ZettelMemory.load(path)
    assert b.id in seen.get(a.id).connections and a.id in seen.get(b.id).connections
