"""The tree-sitter code index: symbols per language, incremental refresh by git
blob, references, the repository map, and anchors that notice code changing."""

from __future__ import annotations

import subprocess
import textwrap
from pathlib import Path

import pytest

pytest.importorskip("tree_sitter")

from zettelkasten_memory.code import CodeIndex  # noqa: E402
from zettelkasten_memory.code.git import remote_identity, repo_identity  # noqa: E402
from zettelkasten_memory.code.index import split_identifier  # noqa: E402

FILES = {
    "pkg/store.py": '''
        """Storage for notes."""
        import json
        from .util import helper

        LIMIT = 10

        class Store:
            """Keeps notes on disk."""

            def save(self, note):
                """Write one note."""
                return helper(json.dumps(note))

            def load(self):
                return self.save({})

        def open_store(path):
            return Store()
    ''',
    "pkg/util.py": '''
        def helper(x):
            return x
    ''',
    "web/app.ts": '''
        import { thing } from "./lib";
        // Greets someone.
        export function greet(name: string): string { return thing(name); }
        export class Greeter { hello(n: string) { return greet(n); } }
        export interface Options { loud: boolean }
        export const shout = (s: string) => s.toUpperCase();
    ''',
    "web/lib.js": '''
        export function thing(x) { return x; }
    ''',
    "core/src/lib.rs": '''
        use std::fmt;
        /// A point.
        pub struct Point { x: i32 }
        impl Point {
            /// Makes one.
            pub fn new(x: i32) -> Self { Point { x } }
        }
        pub fn origin() -> Point { Point::new(0) }
    ''',
    "go/main.go": '''
        package main
        import "fmt"
        type Server struct{}
        // Run starts it.
        func (s *Server) Run() { fmt.Println("x") }
        func main() { s := Server{}; s.Run() }
    ''',
    "scripts/build.sh": '''
        #!/bin/sh
        build() { echo hi; }
        build
    ''',
    "java/App.java": '''
        class App { void run() { helper(); } void helper() {} }
    ''',
    "c/x.c": '''
        #include <stdio.h>
        int add(int a, int b) { return a + b; }
        int main(void) { return add(1, 2); }
    ''',
    "README.md": '''
        # Demo

        A small demo project.

        ## Usage

        Run it.
    ''',
    "data.bin": "",
    ".gitignore": "ignored.py\n",
    "ignored.py": "def secret(): pass\n",
    "node_modules/dep/index.js": "function dep() {}\n",
}


def _git(root: Path, *args: str) -> str:
    return subprocess.run(
        ["git", "-C", str(root), *args], check=True, capture_output=True, text=True
    ).stdout


def _write(root: Path, rel: str, text: str) -> None:
    p = root / rel
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(textwrap.dedent(text).lstrip("\n"))


@pytest.fixture
def repo(tmp_path) -> Path:
    root = tmp_path / "demo"
    root.mkdir()
    _git(root, "init", "-q", "-b", "main")
    _git(root, "config", "user.email", "t@example.com")
    _git(root, "config", "user.name", "T")
    _git(root, "remote", "add", "origin", "git@github.com:Someone/Demo.git")
    for rel, text in FILES.items():
        _write(root, rel, text)
    (root / "data.bin").write_bytes(b"\0\1\2")
    _git(root, "add", "-A")
    _git(root, "add", "-f", "node_modules")
    _git(root, "commit", "-q", "-m", "init")
    return root


@pytest.fixture
def ix(tmp_path) -> CodeIndex:
    index = CodeIndex(tmp_path / "code.db", max_age=0)
    yield index
    index.close()


def _names(ix, root, path):
    return {s["symbol"]: s["kind"] for s in ix.outline(root, path)["symbols"]}


def test_symbols_in_each_language(ix, repo):
    ix.refresh(repo)
    assert _names(ix, repo, "pkg/store.py") == {
        "LIMIT": "constant", "Store": "class", "Store.save": "method",
        "Store.load": "method", "open_store": "function",
    }
    ts = _names(ix, repo, "web/app.ts")
    assert ts["greet"] == "function" and ts["Greeter"] == "class"
    assert ts["Greeter.hello"] == "method" and ts["Options"] == "interface"
    assert ts["shout"] == "function"
    rs = _names(ix, repo, "core/src/lib.rs")
    assert rs["Point"] == "class" and rs["Point.new"] == "method" and rs["origin"] == "function"
    assert _names(ix, repo, "go/main.go")["Server.Run"] == "method"
    assert "build" in _names(ix, repo, "scripts/build.sh")
    assert _names(ix, repo, "java/App.java")["App.run"] == "method"
    assert _names(ix, repo, "c/x.c")["add"] == "function"
    assert _names(ix, repo, "README.md") == {"Demo": "section", "Demo / Usage": "section"}


def test_docs_and_signatures(ix, repo):
    ix.refresh(repo)
    out = ix.outline(repo, "pkg/store.py")
    assert out["doc"] == "Storage for notes."
    save = next(s for s in out["symbols"] if s["symbol"] == "Store.save")
    assert save["signature"] == "def save(self, note)" and save["doc"] == "Write one note."
    greet = ix.symbol("greet", root=repo)[0]
    assert greet["doc"] == "Greets someone."
    assert ix.symbol("Point.new", root=repo)[0]["doc"] == "Makes one."
    assert ix.outline(repo, "README.md")["doc"] == "A small demo project."


def test_ignored_vendored_and_binary_files(ix, repo):
    stats = ix.refresh(repo)
    assert stats["repo"] == "someone/demo"
    paths = {r["path"] for r in ix.search("secret dep", root=repo)}
    assert not paths
    assert ix.outline(repo, "ignored.py") is None
    assert ix.outline(repo, "node_modules/dep/index.js") is None
    assert ix.outline(repo, "data.bin")["symbols"] == []


def test_refresh_is_incremental_and_follows_the_working_tree(ix, repo):
    first = ix.refresh(repo)
    assert first["changed"] == first["files"]
    assert ix.refresh(repo)["changed"] == 0
    # an edit, a new untracked file and a deletion, none committed
    _write(repo, "pkg/util.py", "def helper(x):\n    return x * 2\n\ndef extra():\n    pass\n")
    _write(repo, "pkg/new.py", "def fresh():\n    return 1\n")
    (repo / "web/lib.js").unlink()
    again = ix.refresh(repo)
    assert (again["changed"], again["removed"]) == (2, 1)
    assert ix.symbol("extra", root=repo) and ix.symbol("fresh", root=repo)
    assert not ix.symbol("thing", root=repo)


def test_refresh_is_throttled(tmp_path, repo):
    ix = CodeIndex(tmp_path / "c.db", max_age=60)
    ix.refresh(repo)
    assert ix.refresh(repo).get("skipped")
    assert not ix.refresh(repo, force=True).get("skipped")


def test_search_symbol_and_refs(ix, repo):
    ix.refresh(repo)
    hits = ix.search("open store", root=repo)
    assert hits[0]["symbol"] == "open_store"
    assert ix.symbol("save", root=repo)[0]["symbol"] == "Store.save"
    assert ix.symbol("Store.save", root=repo)[0]["path"] == "pkg/store.py"
    calls = ix.refs("helper", root=repo)
    assert {(r["path"], r["kind"]) for r in calls} >= {("pkg/store.py", "call")}
    imports = ix.refs("json", root=repo)
    assert any(r["kind"] == "import" for r in imports)
    assert any(r["path"] == "c/x.c" for r in ix.refs("add", root=repo))


def test_repo_map_ranks_used_code_and_keeps_to_budget(ix, repo):
    text = ix.repo_map(repo, budget_tokens=2000)
    assert text.startswith("someone/demo @ ")
    assert "pkg/store.py — Storage for notes." in text
    assert "class Store  [save, load]" in text
    small = ix.repo_map(repo, budget_tokens=40)
    assert len(small) <= 40 * 4


def test_anchor_status(ix, repo):
    ix.refresh(repo)
    a_save = ix.anchor(repo, "pkg/store.py", "Store.save")
    a_load = ix.anchor(repo, "pkg/store.py", "load")
    a_file = ix.anchor(repo, str(repo / "pkg/util.py"))
    assert a_save["symbol"] == "Store.save" and a_save["lines"] == "10-12"
    assert a_file == {"repo": "someone/demo", "path": "pkg/util.py",
                      "commit": a_save["commit"], "blob": a_file["blob"]}
    assert ix.anchor_status(a_save, repo)["status"] == "current"

    # edit save only: save changed, load (same file) still current
    text = (repo / "pkg/store.py").read_text().replace("Write one note.", "Write a note.")
    (repo / "pkg/store.py").write_text(text)
    st = ix.anchor_status(a_save, repo)
    assert st["status"] == "changed" and a_save["commit"][:10] in st["detail"]
    assert ix.anchor_status(a_load, repo)["status"] == "current"

    # move helper to another file, then delete util.py
    (repo / "pkg/util.py").unlink()
    _write(repo, "pkg/other.py", "def helper(x):\n    return x\n")
    a_helper = dict(a_file, symbol="helper")
    assert ix.anchor_status(a_helper, repo)["status"] == "moved"
    assert ix.anchor_status(a_file, repo)["status"] == "gone"
    # found by repository name, without a root
    assert ix.anchor_status(a_load)["status"] == "current"
    assert ix.anchor_status({"repo": "nobody/else", "path": "x"})["status"] == "unknown"
    with pytest.raises(ValueError):
        ix.anchor(repo, "pkg/store.py", "nope")


def test_index_tree_finds_each_repository(ix, repo, tmp_path):
    second = tmp_path / "owner" / "other"
    second.mkdir(parents=True)
    _git(second, "init", "-q")
    _write(second, "a.py", "def a():\n    pass\n")
    out = ix.index_tree(tmp_path)
    assert {Path(r["root"]).name for r in out} == {"demo", "other"}
    assert {r["name"] for r in ix.repos()} == {"someone/demo", "local/other"}


@pytest.mark.parametrize(
    "url, ident",
    [
        ("git@github.com:KellerKev/zettelkasten-memory.git", "kellerkev/zettelkasten-memory"),
        ("https://github.com/KellerKev/smcp", "kellerkev/smcp"),
        ("http://localhost:3000/kevadmin/ci-smoketest.git", "kevadmin/ci-smoketest"),
        ("ssh://git@host:2222/group/sub/repo.git", "sub/repo"),
        ("/just/a/path", None),
    ],
)
def test_remote_identity(url, ident):
    assert remote_identity(url) == ident


def test_identity_without_a_remote(tmp_path):
    (tmp_path / "Lone").mkdir()
    _git(tmp_path / "Lone", "init", "-q")
    assert repo_identity(tmp_path / "Lone") == "local/lone"


def test_split_identifier():
    assert split_identifier("ZettelMemory.store_lock") == ["zettel", "memory", "store", "lock"]
    assert split_identifier("HTTPServer2") == ["http", "server", "2"]
