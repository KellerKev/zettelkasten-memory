"""Folding Claude Code's own memory files into zettel."""

from __future__ import annotations

import subprocess
from pathlib import Path

import pytest

pytest.importorskip("tree_sitter")

from zettelkasten_memory.agent import hooks  # noqa: E402
from zettelkasten_memory.agent.claude_memory import (  # noqa: E402
    import_claude_memory, parse, project_dir,
)
from zettelkasten_memory.agent.workspace import Workspace  # noqa: E402


def _slug(path: Path) -> str:
    import re

    return re.sub(r"[^A-Za-z0-9]", "-", str(path.resolve()))


def _mem(projects: Path, project: Path, name: str, text: str) -> Path:
    d = projects / _slug(project) / "memory"
    d.mkdir(parents=True, exist_ok=True)
    (d / name).write_text(text)
    return d / name


def _front(name, typ, desc, body):
    return f'---\nname: {name}\ndescription: "{desc}"\nmetadata:\n  type: {typ}\n---\n\n{body}\n'


@pytest.fixture
def setup(tmp_path, monkeypatch):
    home = tmp_path / "zhome"
    for var in ("ZETTEL_MEMORY_KEY", "ZETTEL_MEMORY_KEY_FILE", "ZETTEL_MEMORY_PASSPHRASE"):
        monkeypatch.setenv(var, "")
        monkeypatch.delenv(var)
    repo = tmp_path / "my_repo.v2"
    repo.mkdir()
    subprocess.run(["git", "-C", str(repo), "init", "-q"], check=True)
    subprocess.run(["git", "-C", str(repo), "remote", "add", "origin", "git@github.com:me/thing.git"],
                   check=True)
    plain = tmp_path / "tax stuff"
    plain.mkdir()
    projects = tmp_path / "projects"
    _mem(projects, repo, "MEMORY.md",
         "- [Build](build.md) — how to build\n- [Lost](lost.md) — the deploy key lives in vault\n")
    _mem(projects, repo, "build.md",
         _front("build", "project", 'Build with \\"pixi\\"', "Run pixi run build. See [[style]]."))
    _mem(projects, repo, "style.md", _front("style", "feedback", "Short commits", "Keep commits short."))
    _mem(projects, repo, "me.md", _front("me", "user", "Kevin is an architect", "Likes working code."))
    _mem(projects, plain, "forms.md", _front("forms", "project", "PDF only", "Send PDFs."))
    gone = tmp_path / "projects" / "-nowhere-old-project" / "memory"
    gone.mkdir(parents=True)
    (gone / "x.md").write_text(_front("x", "project", "old", "An old project fact."))
    return Workspace(home, agent="t", cwd=repo), projects, repo, plain


def test_project_dir_resolves_mangled_names(tmp_path):
    (tmp_path / "a_b" / "c.d-e").mkdir(parents=True)
    assert project_dir(_slug(tmp_path / "a_b" / "c.d-e")) == (tmp_path / "a_b" / "c.d-e").resolve()
    assert project_dir(_slug(tmp_path / "nope")) is None


def test_parse_front_matter():
    meta, body = parse(_front("n", "feedback", 'say \\"hi\\"', "Body."))
    assert meta["type"] == "feedback" and meta["description"] == 'say "hi"' and meta["name"] == "n"
    assert body == "Body."
    assert parse("no front matter") == ({}, "no front matter")


def test_import_maps_scopes_links_and_is_idempotent(setup):
    ws, projects, repo, plain = setup
    r = import_claude_memory(ws, projects=projects)
    by = {a["file"].split("/", 1)[1]: (a["to"], a["kind"]) for a in r["added"]}
    assert by["build.md"] == ("repo:me/thing", "fact")
    assert by["style.md"] == ("global", "preference")
    assert by["me.md"] == ("global", "fact")
    assert by["forms.md"] == ("repo:local/tax stuff", "fact")
    assert by["x.md"] == ("repo:local/nowhere-old-project", "fact")
    assert by["MEMORY.md#lost.md"] == ("repo:me/thing", "note")  # an index line whose file is gone
    assert "MEMORY.md#build.md" not in by
    build = ws.recall("pixi build", scope="repo")[0]
    assert build["content"].startswith('build: Build with "pixi"')
    with ws.session() as mem:
        b = mem.get(build["id"], namespace=None)
        style = next(z for z in mem._zettels.values() if z.source.endswith("/style.md"))
        assert b.namespace != style.namespace and style.id not in b.connections  # never across
    again = import_claude_memory(ws, projects=projects)
    assert (again["added"], again["updated"], again["deleted"], again["unchanged"]) == ([], [], [], 6)


def test_changes_deletions_and_curation_survive(setup):
    ws, projects, repo, plain = setup
    import_claude_memory(ws, projects=projects)
    style = next(r for r in ws.recall("short commits", scope="global"))
    ws.done(style["id"])  # merged by hand into another memory
    forms = ws.recall("PDFs", scope="all")[0]
    moved = ws.move(forms["id"], repo)  # moved to another project
    r = import_claude_memory(ws, projects=projects)
    assert (r["added"], r["updated"], r["deleted"]) == ([], [], [])
    assert ws.recall("short commits", scope="global") == []
    # the file changes: the moved memory is updated where it now lives
    _mem(projects, plain, "forms.md", _front("forms", "project", "PDF or DOCX", "Send PDF or DOCX."))
    r = import_claude_memory(ws, projects=projects)
    assert [u["file"].split("/", 1)[1] for u in r["updated"]] == ["forms.md"]
    now = ws.recall("PDF DOCX", scope="repo")[0]
    assert "DOCX" in now["content"] and [h["id"] for h in ws.history(now["id"])][0] == moved
    # Claude deletes a file: every version goes
    (projects / _slug(plain) / "memory" / "forms.md").unlink()
    r = import_claude_memory(ws, projects=projects)
    assert [d["file"].split("/", 1)[1] for d in r["deleted"]] == ["forms.md"]
    assert ws.get(now["id"]) is None and ws.get(moved) is None


def test_only_one_project(setup):
    ws, projects, repo, plain = setup
    r = import_claude_memory(ws, projects=projects, only=plain)
    assert [a["file"].split("/", 1)[1] for a in r["added"]] == ["forms.md"]


def test_session_start_syncs_that_project(setup, monkeypatch):
    ws, projects, repo, plain = setup
    monkeypatch.setattr("zettelkasten_memory.agent.claude_memory.PROJECTS", projects)
    monkeypatch.setattr(hooks, "_spawn", lambda args, home: None)
    hooks.handle("claude", "SessionStart", {"session_id": "s", "cwd": str(plain), "source": "startup"},
                 home=ws.home, detach=False)
    assert Workspace(ws.home, cwd=plain).recall("PDFs", scope="repo")
