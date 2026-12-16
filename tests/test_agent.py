"""zettel for coding agents: repository-scoped memory with code anchors,
checkpoints and briefings, the Claude Code and Vibe hooks, the installer, the
stash import and the MCP server."""

from __future__ import annotations

import json
import subprocess
import tomllib
from pathlib import Path

import pytest

pytest.importorskip("tree_sitter")

from zettelkasten_memory.agent import hooks, install  # noqa: E402
from zettelkasten_memory.agent.stash import import_stash  # noqa: E402
from zettelkasten_memory.agent.workspace import GLOBAL, Workspace, format_rows  # noqa: E402


def _git(root: Path, *args: str) -> str:
    return subprocess.run(["git", "-C", str(root), *args], check=True,
                          capture_output=True, text=True).stdout


@pytest.fixture
def repo(tmp_path) -> Path:
    root = tmp_path / "proj"
    (root / "src").mkdir(parents=True)
    _git(root, "init", "-q", "-b", "main")
    _git(root, "config", "user.email", "t@example.com")
    _git(root, "config", "user.name", "T")
    _git(root, "remote", "add", "origin", "https://github.com/Owner/Proj.git")
    (root / "src/auth.py").write_text(
        '"""Login and tokens."""\n\n'
        "def refresh_token(t):\n    \"\"\"New token from an old one.\"\"\"\n    return t + 1\n\n"
        "def login(user):\n    return refresh_token(user)\n"
    )
    _git(root, "add", "-A")
    _git(root, "commit", "-q", "-m", "init")
    return root


@pytest.fixture
def home(tmp_path, monkeypatch) -> Path:
    h = tmp_path / "zhome"
    monkeypatch.setenv("ZETTEL_HOME", str(h))
    # Workspace points ZETTEL_MEMORY_KEY_FILE at its key: setenv first, so the
    # variable is restored (removed) after the test and other tests stay unencrypted
    for var in ("ZETTEL_MEMORY_KEY", "ZETTEL_MEMORY_KEY_FILE", "ZETTEL_MEMORY_PASSPHRASE"):
        monkeypatch.setenv(var, "")
        monkeypatch.delenv(var)
    return h


@pytest.fixture
def ws(home, repo) -> Workspace:
    return Workspace(home, agent="test-agent", cwd=repo)


def test_remember_and_recall_by_scope(ws, repo, tmp_path):
    d = ws.remember("tokens refresh every hour because the IdP caps sessions", kind="decision",
                    code=["src/auth.py:refresh_token"])
    assert d["scope"] == "repo" and d["code"] == ["src/auth.py:refresh_token"]
    g = ws.remember("the user prefers short commit messages", kind="preference", scope="global")
    assert g["scope"] == "global"
    plain = tmp_path / "Notes"
    plain.mkdir()
    other = Workspace(ws.home, agent="x", cwd=plain)  # a directory that is not a repository
    o = other.remember("a note about my notes folder", code=["x.py"])
    assert o["scope"] == "repo" and "git repository" in o["warnings"][0]
    assert other.recall("notes folder", scope="repo")[0]["id"] == o["id"]
    assert ws.recall("notes folder", scope="repo") == []  # kept apart from the repository
    assert other.briefing().startswith("# zettel memory: local/notes (")
    nowhere = Workspace(ws.home, agent="x", cwd=tmp_path / "missing")
    n = nowhere.remember("made from nowhere")
    assert n["scope"] == "global" and n["warnings"]

    both = ws.recall("tokens refresh hour commit messages")
    assert {r["scope"] for r in both} == {"repo", "global"}
    assert not any("made from nowhere" in r["content"] for r in both if r["scope"] == "repo")
    assert {r["scope"] for r in ws.recall("tokens refresh", scope="repo")} == {"repo"}
    assert all(r["scope"] == "global" for r in ws.recall("commit messages", scope="global"))
    row = next(r for r in both if r["id"] == d["id"])
    assert row["kind"] == "decision" and row["by"] == "test-agent"
    assert row["code"] == [{"at": "src/auth.py:refresh_token", "status": "current", "detail": ""}]
    with pytest.raises(ValueError):
        ws.recall("x", scope="nowhere")
    with pytest.raises(ValueError):
        ws.remember("x", kind="gossip")


def test_memories_notice_when_their_code_changes(ws, repo):
    d = ws.remember("refresh_token adds one", kind="fact", code=["refresh_token"])
    login = ws.remember("login delegates to refresh_token", kind="fact", code=["src/auth.py:login"])
    whole = ws.remember("auth.py has no I/O", kind="fact", code=["src/auth.py"])
    text = (repo / "src/auth.py").read_text().replace("t + 1", "t + 2")
    (repo / "src/auth.py").write_text(text)
    ws.code._fresh.clear()
    rows = {r["id"]: r for r in ws.recall("refresh_token login auth", limit=10)}
    assert rows[d["id"]]["code"][0]["status"] == "changed"
    assert rows[login["id"]]["code"][0]["status"] == "current"  # same file, untouched function
    assert rows[whole["id"]]["code"][0]["status"] == "changed"
    assert "CHANGED" in format_rows([rows[d["id"]]])
    warn = ws.remember("about nothing", code=["no_such_symbol"])
    assert warn["warnings"] and "code" not in warn


def test_replace_link_done_forget_history(ws):
    a = ws.remember("deploys go through staging first", kind="fact")
    b = ws.remember("deploys go straight to production", kind="fact", replaces=a["id"])
    hist = ws.history(b["id"])
    assert [h["id"] for h in hist] == [a["id"], b["id"]] and hist[0]["status"] == "superseded"
    assert [r["id"] for r in ws.recall("deploys")] == [b["id"]]
    t = ws.remember("add a retry to the deploy script", kind="todo", related=[b["id"]])
    assert t["linked"] == [b["id"]]
    assert [x["id"] for x in ws.todos()] == [t["id"]]
    assert ws.done(t["id"]) and ws.todos() == []
    assert ws.forget(b["id"]) and ws.get(b["id"]) is None


def test_named_memories_are_found_by_name_from_any_project(ws, repo, tmp_path):
    a = ws.remember("the venue holds 200 people", kind="fact", tags=["Project X"])
    b = ws.remember("budget is 40k", kind="fact", tags=["#project_x", "money"])
    ws.remember("unrelated: the office budget is 5k", kind="fact")
    elsewhere = tmp_path / "Elsewhere"
    elsewhere.mkdir()
    other = Workspace(ws.home, agent="vibe", cwd=elsewhere)  # another project, no git
    c = other.remember("speaker list is due friday", kind="todo", tags=["project x"])

    # by name, from anywhere: every project, newest first
    rows = other.recall(tag="project x")
    assert [r["id"] for r in rows] == [c["id"], b["id"], a["id"]]
    assert rows[1]["tags"] == ["money", "project-x"]
    assert "#money #project-x" in format_rows([rows[1]])
    assert [r["id"] for r in ws.recall(tag="project-x", scope="repo")] == [b["id"], a["id"]]
    assert [r["id"] for r in ws.recall(tag="project x", kind="todo")] == [c["id"]]
    # with a query, within the name
    assert [r["id"] for r in ws.recall("budget", tag="project x")] == [b["id"]]
    # a query that is a name puts that name's memories first, from any project
    assert {r["id"] for r in other.recall("Project X")[:3]} == {a["id"], b["id"], c["id"]}
    assert ws.recall(tag="nothing-called-this") == []

    # names survive an update unless replaced, and can be changed in place
    b2 = ws.remember("budget is 45k", kind="fact", replaces=b["id"])
    assert ws.get(b2["id"])["tags"] == ["money", "project-x"]
    assert ws.tag(a["id"], add=["Venue"], remove=["project x"]) == ["venue"]
    assert ws.tag(a["id"], add=["venue"]) == ["venue"]  # idempotent
    assert ws.recall(tag="venue")[0]["id"] == a["id"]
    assert a["id"] not in {r["id"] for r in ws.recall(tag="project x")}
    ws.done(c["id"])
    listed = {t["tag"]: t for t in ws.tags()}
    assert listed["project-x"]["memories"] == 1 and listed["money"]["scopes"] == ["repo"]
    assert "venue" in listed and len(listed) == 3

    # tags persist through the journal and a reload
    again = Workspace(ws.home, agent="x", cwd=repo)
    assert again.get(a["id"])["tags"] == ["venue"]

    with pytest.raises(ValueError):
        ws.recall()
    with pytest.raises(ValueError):
        ws.tag(a["id"])
    with pytest.raises(ValueError):
        ws.tag("0" * 16, add=["x"])
    with pytest.raises(ValueError):
        ws.remember("x", tags=["]]] ---"])
    assert ws.tag(a["id"], add=["a]b \"c"]) == ["ab-c", "venue"]  # header-safe


def test_checkpoints_replace_each_other_and_are_capped(ws, monkeypatch):
    monkeypatch.setattr("zettelkasten_memory.agent.workspace.KEEP_CHECKPOINTS", 3)
    ids = [ws.checkpoint(f"step {i} done", next_steps=[f"do {i + 1}"])["id"] for i in range(5)]
    with ws.session() as mem:
        cks = [z for z in mem._zettels.values() if z.metadata.get("kind") == "checkpoint"]
    assert len(cks) == 3
    current = [z for z in cks if z.status() == "current"]
    assert [z.id for z in current] == [ids[-1]]
    assert "Next:\n- do 5" in current[0].content and current[0].metadata["branch"] == "main"


def test_briefing(ws, repo):
    ws.checkpoint("halfway through the token refactor", next_steps=["wire login"])
    ws.remember("fix the flaky login test", kind="todo")
    ws.remember("tokens are opaque strings", kind="decision", code=["refresh_token"])
    ws.remember("always run pixi, never pip", kind="preference", scope="global")
    text = ws.briefing()
    assert text.startswith("# zettel memory: owner/proj (main @ ")
    for part in ("## Last checkpoint", "halfway through", "## Open todos", "flaky login",
                 "## Recent decisions", "## Preferences", "never pip", "## Code map",
                 "src/auth.py — Login and tokens."):
        assert part in text
    (repo / "src/auth.py").write_text("def other():\n    pass\n")
    ws.code._fresh.clear()
    assert "src/auth.py:refresh_token gone" in ws.briefing()


def test_memory_store_is_encrypted_with_the_home_key(home, repo):
    ch = install.Changes(dry_run=False)
    install.setup_home(ch, home, embeddings="tfidf")
    assert oct((home / "key").stat().st_mode & 0o777) == "0o600"
    ws = Workspace(home, agent="t", cwd=repo)
    ws.remember("a secret plan", scope="global")
    assert (home / "memory.json").read_bytes()[:4] == b"ZMEM"
    assert ws.recall("secret plan")[0]["content"] == "a secret plan"


def test_summaries_make_files_findable_by_meaning(ws, repo):
    assert ws.summarize_repo()["added"] == 1
    assert ws.summarize_repo() == {"added": 0, "updated": 0, "unchanged": 1, "removed": 0}
    found = ws.code_search("tokens")
    assert found["symbols"][0]["symbol"] == "refresh_token"
    assert found["files"][0]["path"] == "src/auth.py"
    # summaries stay out of plain recall
    assert all(r["kind"] != "summary" for r in ws.recall("login tokens"))
    (repo / "src/auth.py").write_text('"""Only login now."""\n\ndef login(u):\n    return u\n')
    ws.code._fresh.clear()
    ws.code.refresh(repo)
    assert ws.summarize_repo()["updated"] == 1
    (repo / "src/auth.py").unlink()
    ws.code.refresh(repo, force=True)
    assert ws.summarize_repo()["removed"] == 1


# ---------------------------------------------------------------------- hooks
def _transcript(tmp_path, repo) -> str:
    lines = [
        {"type": "user", "message": {"role": "user", "content": "please refactor the tokens"}},
        {"type": "assistant", "message": {"content": [
            {"type": "tool_use", "name": "Edit", "input": {"file_path": str(repo / "src/auth.py")}},
            {"type": "tool_use", "name": "Read", "input": {"file_path": str(repo / "README")}},
        ]}},
        {"type": "user", "message": {"content": [{"type": "tool_result", "content": "ok"}]}},
        {"type": "user", "message": {"content": [{"type": "text", "text": "now add tests"}]}},
    ]
    p = tmp_path / "t.jsonl"
    p.write_text("\n".join(json.dumps(x) for x in lines) + "\n")
    return str(p)


def test_claude_hooks_brief_and_checkpoint(home, repo, tmp_path):
    base = {"session_id": "sess-1", "cwd": str(repo), "transcript_path": _transcript(tmp_path, repo)}
    out = json.loads(hooks.handle("claude", "SessionStart", {**base, "source": "startup"},
                                  home=home, detach=False))
    ctx = out["hookSpecificOutput"]
    assert ctx["hookEventName"] == "SessionStart" and ctx["additionalContext"].startswith("# zettel memory")
    # nothing happened yet (no edits in a transcript, git unchanged): no checkpoint
    quiet = {**base, "transcript_path": str(tmp_path / "none.jsonl"), "trigger": "auto"}
    assert "zettel memories" in hooks.handle("claude", "PreCompact", quiet, home=home, detach=False)
    ws = Workspace(home, cwd=repo)
    assert ws.todos() == [] and not ws.recall("session", kind="checkpoint")
    # an edit (uncommitted) and a commit
    (repo / "src/auth.py").write_text((repo / "src/auth.py").read_text() + "\n# more\n")
    (repo / "NEW.md").write_text("x\n")
    _git(repo, "add", "NEW.md")
    _git(repo, "commit", "-q", "-m", "add notes")
    hooks.handle("claude", "PreCompact", {**base, "trigger": "auto"}, home=home, detach=False)
    ck = ws.recall("session compacted", kind="checkpoint")[0]
    assert "claude-code session sess-1 was compacted (auto) on branch main." in ck["content"]
    assert 'Last requests: "please refactor the tokens" | "now add tests"' in ck["content"]
    assert "add notes" in ck["content"] and "Files edited: src/auth.py" in ck["content"]
    hooks.handle("claude", "PostCompact", {**base, "compact_summary": "We refactored tokens."},
                 home=home, detach=False)
    ck2 = ws.recall("refactored tokens", kind="checkpoint")[0]
    assert ck2["content"].startswith("We refactored tokens.") and ck2["id"] != ck["id"]
    assert [h["id"] for h in ws.history(ck2["id"])][-2:] == [ck["id"], ck2["id"]]
    hooks.handle("claude", "SessionEnd", {**base, "reason": "logout"}, home=home, detach=False)
    assert "session sess-1 ended (logout)" in ws.recall("ended", kind="checkpoint")[0]["content"]


def test_vibe_hooks(home, repo):
    base = {"session_id": "v-1", "cwd": str(repo), "transcript_path": "/nonexistent"}
    out = json.loads(hooks.handle("vibe", "session_start", {**base, "source": "startup"},
                                  home=home, detach=False))
    assert out["hook_specific_output"]["additional_context"].startswith("# zettel memory")
    (repo / "src/new.py").write_text("x = 1\n")
    hooks.handle("vibe", "session_end", {**base, "reason": "exit"}, home=home, detach=False)
    ck = Workspace(home, cwd=repo).recall("session ended", kind="checkpoint")[0]["content"]
    assert ck.startswith("mistral-vibe session v-1 ended (exit) on branch main.")
    assert "?? src/new.py" in ck


def test_hook_command_never_fails(home, monkeypatch, capsys):
    monkeypatch.setattr("sys.stdin", __import__("io").StringIO("not json"))
    assert hooks.run("claude", "SessionStart") == 0
    assert "failed" in (home / "hooks.log").read_text()


def test_end_hook_detaches(home, repo, monkeypatch):
    spawned = []
    monkeypatch.setattr(hooks, "_spawn", lambda args, h: spawned.append(args))
    hooks.handle("vibe", "session_end", {"session_id": "s/../x", "cwd": str(repo)}, home=home)
    assert spawned and spawned[0][:3] == ["hook", "vibe", "session_end"]
    pending = Path(spawned[0][-1])
    assert pending.parent == home / "sessions" and json.loads(pending.read_text())["cwd"] == str(repo)


# ---------------------------------------------------------------------- install
def test_install_and_uninstall_round_trip(home, tmp_path, monkeypatch):
    monkeypatch.setattr(install.shutil, "which", lambda name: None)  # no claude CLI here
    settings = tmp_path / "claude" / "settings.json"
    settings.parent.mkdir()
    other_hook = {"matcher": "startup", "hooks": [{"type": "command", "command": "echo hi"}]}
    settings.write_text(json.dumps({"model": "x", "hooks": {"SessionStart": [other_hook]}}))
    vh = tmp_path / "vibe"
    vh.mkdir()
    original = '[[mcp_servers]]\nname = "duck"\ntransport = "stdio"\ncommand = "uvx"\n'
    (vh / "config.toml").write_text(original)

    dry = install.Changes(dry_run=True)
    install.install_claude(dry, home, settings=settings, skills=tmp_path / "cskills")
    assert all(line.startswith(("would", "claude is not")) for line in dry.log)
    assert json.loads(settings.read_text())["hooks"] == {"SessionStart": [other_hook]}

    for _ in range(2):  # idempotent
        ch = install.Changes(dry_run=False)
        install.install_claude(ch, home, settings=settings, skills=tmp_path / "cskills")
        install.install_vibe(ch, home, vibe_home=vh)
    data = json.loads(settings.read_text())
    assert data["model"] == "x" and data["hooks"]["SessionStart"][0] == other_hook
    assert len(data["hooks"]["SessionStart"]) == 2 and set(data["hooks"]) == {
        "SessionStart", "PreCompact", "PostCompact", "SessionEnd"}
    cmd = data["hooks"]["PreCompact"][0]["hooks"][0]["command"]
    assert cmd.endswith("hook claude PreCompact")
    assert (tmp_path / "cskills/zettel-memory/SKILL.md").exists()
    cfg = tomllib.loads((vh / "config.toml").read_text())
    assert [s["name"] for s in cfg["mcp_servers"]] == ["duck", "zettel"]
    z = cfg["mcp_servers"][1]
    assert z["args"][-1] == "mcp" and z["env"]["ZETTEL_AGENT"] == "mistral-vibe"
    vhooks = tomllib.loads((vh / "hooks.toml").read_text())["hooks"]
    assert [(h["type"], h["command"].split()[-1]) for h in vhooks] == [
        ("session_start", "session_start"), ("session_end", "session_end")]
    assert (vh / "skills/zettel-code/SKILL.md").exists()
    assert list(vh.glob("config.toml.bak.zettel-*"))

    ch = install.Changes(dry_run=False)
    install.uninstall_claude(ch, settings=settings, skills=tmp_path / "cskills")
    install.uninstall_vibe(ch, vibe_home=vh)
    assert json.loads(settings.read_text()) == {"model": "x", "hooks": {"SessionStart": [other_hook]}}
    assert (vh / "config.toml").read_text() == original
    assert not (vh / "skills/zettel-code").exists() and not (tmp_path / "cskills/zettel-memory").exists()


def test_install_refuses_a_foreign_zettel_server(home, tmp_path):
    vh = tmp_path / "vibe"
    vh.mkdir()
    (vh / "config.toml").write_text('[[mcp_servers]]\nname = "zettel"\ntransport = "stdio"\ncommand = "x"\n')
    with pytest.raises(RuntimeError):
        install.install_vibe(install.Changes(dry_run=False), home, vibe_home=vh)


# ---------------------------------------------------------------------- stash
STASH_ROWS = {
    "episodes": [
        {"id": 1, "slug": "/", "content": "velvet-canoe test marker", "t": 1.7e9},
        {"id": 2, "slug": "/", "content": "velvet-canoe test marker", "t": 1.7e9},
        {"id": 3, "slug": "/projects/proj", "content": "router uses qwen for chat", "t": 1.7e9},
    ],
    "facts": [{"id": 9, "slug": "/self/limits", "content": "context is 32k", "t": None, "confidence": 0.9}],
    "relationships": [{"id": 4, "slug": "/projects/proj", "content": "router —uses→ qwen", "t": 1.7e9,
                       "confidence": 0.8}],
    "patterns": [], "goals": [{"id": 5, "slug": "/", "content": "migrate memory", "t": 1.7e9}],
    "failures": [],
}


def test_stash_import(ws, repo):
    mapping = {"/projects/proj": str(repo)}
    dry = import_stash(ws, rows=STASH_ROWS, mapping=mapping, dry_run=True)
    assert len(dry["imported"]) == 5 and dry["skipped"] == 1  # the duplicate marker
    assert ws.recall("velvet canoe", scope="all") == []
    report = import_stash(ws, rows=STASH_ROWS, mapping=mapping)
    by = {i["from"]: (i["to"], i["kind"]) for i in report["imported"]}
    assert by["stash:episodes/3"] == ("repo:owner/proj", "note")
    assert by["stash:facts/9"] == (GLOBAL, "fact")
    assert by["stash:relationships/4"] == ("repo:owner/proj", "fact")
    assert by["stash:goals/5"] == (GLOBAL, "todo")
    assert ws.recall("router qwen", scope="repo")
    assert [t["content"] for t in ws.todos()] == ["migrate memory"]
    again = import_stash(ws, rows=STASH_ROWS, mapping=mapping)
    assert again["imported"] == [] and again["skipped"] == 6


# ---------------------------------------------------------------------- MCP server
@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["auto", "legacy"])
async def test_mcp_server_tools(ws, repo, mode):
    pytest.importorskip("mcp.server.mcpserver")
    from mcp.client import Client

    from zettelkasten_memory.agent.server import create_server

    server = create_server(ws)
    async with Client(server, mode=mode) as client:
        names = {t.name for t in (await client.list_tools()).tools}
        assert names == {"recall", "remember", "forget", "done", "history", "todos", "checkpoint",
                         "briefing", "repo_map", "code_search", "code_symbol", "code_refs",
                         "code_outline", "code_index", "tag", "tags"}

        async def call(tool, **args):
            res = await client.call_tool(tool, args)
            return res.content[0].text

        made = json.loads(await call("remember", content="login calls refresh_token",
                                     kind="fact", code=["src/auth.py:login"]))
        assert len(made["id"]) == 16
        assert "login calls refresh_token" in await call("recall", query="login refresh")
        assert "error" in json.loads(await call("remember", content="x", kind="checkpoint"))
        assert "error" in json.loads(await call("forget", id="../../etc"))
        assert json.loads(await call("code_symbol", name="refresh_token"))[0]["path"] == "src/auth.py"
        assert json.loads(await call("code_refs", name="refresh_token"))[0]["kind"] == "call"
        assert json.loads(await call("code_outline", path="src/auth.py"))["doc"] == "Login and tokens."
        assert (await call("repo_map")).startswith("owner/proj @ ")
        assert json.loads(await call("checkpoint", summary="all good"))["scope"] == "repo"
        assert "all good" in await call("briefing")
        assert json.loads(await call("tag", id=made["id"], add=["Project X"]))["tags"] == ["project-x"]
        assert "login calls refresh_token" in await call("recall", tag="project x")
        assert json.loads(await call("tags"))[0]["tag"] == "project-x"
        assert "error" in json.loads(await call("recall"))


def test_two_agents_writing_at_once_lose_nothing(home, repo):
    import sys

    src = str(Path(__file__).resolve().parent.parent / "src")
    script = (
        "import sys\n"
        "from zettelkasten_memory.agent.workspace import Workspace\n"
        "ws = Workspace(sys.argv[1], agent=sys.argv[2], cwd=sys.argv[3])\n"
        "for i in range(15):\n"
        "    ws.remember(f'{sys.argv[2]} note number {i}')\n"
    )
    procs = [
        subprocess.Popen([sys.executable, "-c", script, str(home), name, str(repo)],
                         env={"PYTHONPATH": src, "PATH": "/usr/bin:/bin", "HOME": str(home)})
        for name in ("claude-code", "mistral-vibe")
    ]
    assert [p.wait(timeout=120) for p in procs] == [0, 0]
    ws = Workspace(home, cwd=repo)
    with ws.session() as mem:
        by = sorted(z.recorded_by for z in mem._zettels.values())
    assert by == ["claude-code"] * 15 + ["mistral-vibe"] * 15


def test_a_session_begun_before_install_does_not_checkpoint_a_clean_tree(home, repo):
    # no SessionStart record, no transcript, no changes: nothing to record
    hooks.handle("claude", "SessionEnd", {"session_id": "old", "cwd": str(repo), "reason": "other"},
                 home=home, detach=False)
    assert not Workspace(home, cwd=repo).recall("session", kind="checkpoint")
