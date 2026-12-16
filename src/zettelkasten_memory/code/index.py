"""A code index in SQLite: the files, symbols and references of git
repositories, kept in step with the working tree.

Re-indexing is incremental by git blob id, so after the first pass only the
files that changed are parsed again, and every query first brings the
repository up to date (at most every ``max_age`` seconds), so answers are
never older than the files on disk. One database holds any number of
repositories (``~/.zettel/code.db`` by default); several processes can use
it at once (WAL).

Matching a reference to a definition is by name: ``refs("save")`` lists
every call of anything called ``save``. That is a heuristic, not type
resolution; the tools say so.
"""

from __future__ import annotations

import os
import re
import sqlite3
import threading
import time
from pathlib import Path
from typing import Any

from . import git as gitmod
from .languages import language_of
from .parse import parse

MAX_FILE_BYTES = 1_000_000
BATCH = 400
SKIP_DIRS = frozenset(
    {
        "node_modules", "vendor", "dist", "build", "target", "out", ".venv", "venv", "env",
        "__pycache__", ".pixi", ".tox", ".mypy_cache", ".pytest_cache", "third_party",
        "site-packages", ".next", ".nuxt", "coverage", ".gradle", "bower_components",
    }
)
SKIP_SUFFIXES = (".min.js", ".min.css", ".map", ".lock", "-lock.json", ".pb.go", "_pb2.py")

SCHEMA = """
PRAGMA journal_mode=WAL;
CREATE TABLE IF NOT EXISTS repos(
  id INTEGER PRIMARY KEY, root TEXT UNIQUE NOT NULL, name TEXT NOT NULL,
  head TEXT NOT NULL DEFAULT '', branch TEXT NOT NULL DEFAULT '', indexed_at REAL NOT NULL DEFAULT 0);
CREATE INDEX IF NOT EXISTS repos_name ON repos(name);
CREATE TABLE IF NOT EXISTS files(
  id INTEGER PRIMARY KEY, repo INTEGER NOT NULL REFERENCES repos(id) ON DELETE CASCADE,
  path TEXT NOT NULL, blob TEXT NOT NULL, lang TEXT, lines INTEGER, size INTEGER,
  doc TEXT NOT NULL DEFAULT '', error TEXT NOT NULL DEFAULT '', UNIQUE(repo, path));
CREATE TABLE IF NOT EXISTS symbols(
  id INTEGER PRIMARY KEY, file INTEGER NOT NULL REFERENCES files(id) ON DELETE CASCADE,
  name TEXT NOT NULL, qualified TEXT NOT NULL, kind TEXT NOT NULL,
  start INTEGER NOT NULL, end INTEGER NOT NULL, signature TEXT NOT NULL, doc TEXT NOT NULL,
  body_hash TEXT NOT NULL, top_level INTEGER NOT NULL);
CREATE INDEX IF NOT EXISTS symbols_file ON symbols(file);
CREATE INDEX IF NOT EXISTS symbols_name ON symbols(name);
CREATE INDEX IF NOT EXISTS symbols_qualified ON symbols(qualified);
CREATE TABLE IF NOT EXISTS refs(
  file INTEGER NOT NULL REFERENCES files(id) ON DELETE CASCADE,
  name TEXT NOT NULL, line INTEGER NOT NULL, kind TEXT NOT NULL);
CREATE INDEX IF NOT EXISTS refs_file ON refs(file);
CREATE INDEX IF NOT EXISTS refs_name ON refs(name);
CREATE VIRTUAL TABLE IF NOT EXISTS symbols_fts USING fts5(
  name, terms, signature, doc, path, tokenize='porter unicode61');
"""


def default_db_path() -> Path:
    return Path(os.environ.get("ZETTEL_HOME") or Path.home() / ".zettel") / "code.db"


_CAMEL = re.compile(r"[A-Z]+(?=[A-Z][a-z])|[A-Z]?[a-z]+|[A-Z]+|\d+")


def split_identifier(name: str) -> list[str]:
    """'ZettelMemory.store_lock' -> ['zettel', 'memory', 'store', 'lock']."""
    out = []
    for part in re.split(r"[^A-Za-z0-9]+", name):
        out.extend(w.lower() for w in _CAMEL.findall(part))
    return out


def _skipped(path: str, size: int) -> bool:
    parts = path.split("/")
    if any(p in SKIP_DIRS for p in parts[:-1]):
        return True
    return path.endswith(SKIP_SUFFIXES)


class CodeIndex:
    """The code index at *db_path* (default ``~/.zettel/code.db``)."""

    def __init__(self, db_path: str | Path | None = None, *, max_age: float = 2.0):
        self.path = Path(db_path) if db_path else default_db_path()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.max_age = max_age
        self._lock = threading.RLock()
        self._db = sqlite3.connect(self.path, timeout=30, check_same_thread=False)
        self._db.row_factory = sqlite3.Row
        self._db.execute("PRAGMA foreign_keys=ON")
        self._db.execute("PRAGMA busy_timeout=30000")
        with self._lock:
            self._db.executescript(SCHEMA)
        self._fresh: dict[str, float] = {}
        try:
            os.chmod(self.path, 0o600)
        except OSError:
            pass

    def close(self) -> None:
        with self._lock:
            self._db.close()

    # ------------------------------------------------------------------ indexing
    def refresh(self, root: str | Path, *, force: bool = False) -> dict[str, Any]:
        """Bring the repository containing *root* up to date. Cheap when
        nothing changed (one ``git ls-files``); skipped entirely if it was
        refreshed less than ``max_age`` seconds ago, unless *force*."""
        top = gitmod.repo_root(root)
        if top is None:
            raise ValueError(f"{root} is not inside a git repository")
        key = str(top)
        if not force and time.monotonic() - self._fresh.get(key, -1e9) < self.max_age:
            return {"root": key, "skipped": True}
        t0 = time.monotonic()
        name = gitmod.repo_identity(top)
        files = [f for f in gitmod.list_files(top) if not _skipped(f.path, f.size)]
        with self._lock:
            db = self._db
            db.execute(
                "INSERT INTO repos(root, name) VALUES(?, ?) ON CONFLICT(root) DO UPDATE SET name=excluded.name",
                (key, name),
            )
            repo_id = db.execute("SELECT id FROM repos WHERE root=?", (key,)).fetchone()[0]
            known = {
                r["path"]: (r["id"], r["blob"])
                for r in db.execute("SELECT id, path, blob FROM files WHERE repo=?", (repo_id,))
            }
            present = {f.path for f in files}
            gone = [fid for path, (fid, _b) in known.items() if path not in present]
            changed = [f for f in files if known.get(f.path, (None, None))[1] != f.blob]
            for fid in gone:
                self._drop_file(fid)
            parsed = 0
            for n, f in enumerate(changed, 1):
                parsed += self._index_file(repo_id, top, f, known.get(f.path, (None, None))[0])
                if n % BATCH == 0:
                    db.commit()
            db.execute(
                "UPDATE repos SET head=?, branch=?, indexed_at=? WHERE id=?",
                (gitmod.head(top), gitmod.branch(top), time.time(), repo_id),
            )
            db.commit()
        self._fresh[key] = time.monotonic()
        return {
            "root": key,
            "repo": name,
            "files": len(files),
            "changed": len(changed),
            "parsed": parsed,
            "removed": len(gone),
            "seconds": round(time.monotonic() - t0, 3),
        }

    def index_tree(self, top: str | Path, *, max_depth: int = 4) -> list[dict[str, Any]]:
        """Index every git repository under *top* (e.g. ``~/forgejo``, whose
        clones sit at ``<owner>/<repo>``). Does not descend into a repository."""
        out = []
        top = Path(top).expanduser()
        stack = [(top, 0)]
        while stack:
            d, depth = stack.pop()
            if (d / ".git").exists():
                try:
                    out.append(self.refresh(d, force=True))
                except (ValueError, gitmod.GitError) as exc:
                    out.append({"root": str(d), "error": str(exc)})
                continue
            if depth >= max_depth:
                continue
            try:
                kids = sorted(p for p in d.iterdir() if p.is_dir() and not p.name.startswith("."))
            except OSError:
                continue
            stack.extend((k, depth + 1) for k in reversed(kids) if k.name not in SKIP_DIRS)
        return out

    def _drop_file(self, fid: int) -> None:
        db = self._db
        db.execute("DELETE FROM symbols_fts WHERE rowid IN (SELECT id FROM symbols WHERE file=?)", (fid,))
        db.execute("DELETE FROM files WHERE id=?", (fid,))  # cascades to symbols, refs

    def _index_file(self, repo_id: int, root: Path, f: gitmod.TrackedFile, fid: int | None) -> int:
        db = self._db
        lang = language_of(f.path)
        if fid is not None:
            db.execute("DELETE FROM symbols_fts WHERE rowid IN (SELECT id FROM symbols WHERE file=?)", (fid,))
            db.execute("DELETE FROM symbols WHERE file=?", (fid,))
            db.execute("DELETE FROM refs WHERE file=?", (fid,))
        result = None
        if lang is not None and f.size <= MAX_FILE_BYTES:
            try:
                src = (root / f.path).read_bytes()
            except OSError:
                src = None
            if src is not None and b"\0" not in src[:8192]:
                result = parse(lang, src)
        row = (
            f.blob,
            lang,
            result.lines if result else None,
            f.size,
            result.doc if result else "",
            result.error if result else "",
        )
        if fid is None:
            fid = db.execute(
                "INSERT INTO files(repo, path, blob, lang, lines, size, doc, error) VALUES(?,?,?,?,?,?,?,?)",
                (repo_id, f.path, *row),
            ).lastrowid
        else:
            db.execute(
                "UPDATE files SET blob=?, lang=?, lines=?, size=?, doc=?, error=? WHERE id=?",
                (*row, fid),
            )
        if result is None:
            return 0
        for s in result.symbols:
            sid = db.execute(
                "INSERT INTO symbols(file, name, qualified, kind, start, end, signature, doc, body_hash, top_level)"
                " VALUES(?,?,?,?,?,?,?,?,?,?)",
                (fid, s.name, s.qualified, s.kind, s.start, s.end, s.signature, s.doc, s.body_hash,
                 int(s.top_level)),
            ).lastrowid
            db.execute(
                "INSERT INTO symbols_fts(rowid, name, terms, signature, doc, path) VALUES(?,?,?,?,?,?)",
                (sid, s.qualified, " ".join(split_identifier(s.qualified)), s.signature, s.doc,
                 " ".join(split_identifier(f.path))),
            )
        db.executemany(
            "INSERT INTO refs(file, name, line, kind) VALUES(?,?,?,?)",
            [(fid, r.name, r.line, r.kind) for r in result.refs],
        )
        return 1

    # ------------------------------------------------------------------ lookups
    def repo(self, root: str | Path) -> dict[str, Any] | None:
        """The indexed repository containing *root* (refreshed first)."""
        top = gitmod.repo_root(root)
        if top is None:
            return None
        self.refresh(top)
        with self._lock:
            row = self._db.execute("SELECT * FROM repos WHERE root=?", (str(top),)).fetchone()
            if row is None:
                return None
            n = self._db.execute(
                "SELECT COUNT(*), COUNT(lang), COALESCE(SUM(lines),0) FROM files WHERE repo=?", (row["id"],)
            ).fetchone()
            syms = self._db.execute(
                "SELECT COUNT(*) FROM symbols JOIN files ON files.id=symbols.file WHERE files.repo=?",
                (row["id"],),
            ).fetchone()[0]
        return {
            "id": row["id"], "root": row["root"], "repo": row["name"], "head": row["head"],
            "branch": row["branch"], "indexed_at": row["indexed_at"], "files": n[0],
            "parsed_files": n[1], "lines": n[2], "symbols": syms,
        }

    def repos(self) -> list[dict[str, Any]]:
        with self._lock:
            return [dict(r) for r in self._db.execute("SELECT * FROM repos ORDER BY name, root")]

    def _repo_id(self, root: str | Path | None) -> int | None:
        if root is None:
            return None
        info = self.repo(root)
        if info is None:
            raise ValueError(f"{root} is not inside a git repository")
        return info["id"]

    @staticmethod
    def _symbol_row(r: sqlite3.Row) -> dict[str, Any]:
        d = {
            "symbol": r["qualified"], "kind": r["kind"], "path": r["path"],
            "lines": f"{r['start']}-{r['end']}", "signature": r["signature"],
        }
        if r["doc"]:
            d["doc"] = r["doc"]
        if "repo_name" in r.keys():
            d["repo"] = r["repo_name"]
        return d

    _SYMBOL_SELECT = (
        "SELECT symbols.*, files.path AS path, repos.name AS repo_name FROM symbols "
        "JOIN files ON files.id=symbols.file JOIN repos ON repos.id=files.repo "
    )

    def search(self, query: str, *, root: str | Path | None = None, limit: int = 20) -> list[dict]:
        """Symbols whose name, signature, doc or path match *query* (BM25),
        in the repository at *root* or in every indexed one."""
        terms = sorted({t for w in re.findall(r"\w+", query) for t in [w.lower(), *split_identifier(w)]})
        if not terms:
            return []
        match = " OR ".join(f'"{t}"*' for t in terms)
        repo_id = self._repo_id(root)
        sql = (
            self._SYMBOL_SELECT + "JOIN symbols_fts ON symbols_fts.rowid=symbols.id "
            "WHERE symbols_fts MATCH ? " + ("AND files.repo=? " if repo_id else "")
            + "ORDER BY bm25(symbols_fts, 8.0, 4.0, 2.0, 1.0, 2.0) * "
            "CASE WHEN files.path GLOB '*test*' OR files.path GLOB '*spec*' THEN 0.5 ELSE 1.0 END LIMIT ?"
        )
        args: list[Any] = [match] + ([repo_id] if repo_id else []) + [max(1, min(limit, 200))]
        with self._lock:
            return [self._symbol_row(r) for r in self._db.execute(sql, args)]

    def symbol(self, name: str, *, root: str | Path | None = None, limit: int = 20) -> list[dict]:
        """Definitions of *name*: an exact qualified name ('Class.method'),
        a dotted suffix of one, or a plain name."""
        repo_id = self._repo_id(root)
        where = "(symbols.qualified=? OR symbols.name=? OR symbols.qualified LIKE ?)"
        args: list[Any] = [name, name, "%." + name]
        if repo_id:
            where += " AND files.repo=?"
            args.append(repo_id)
        sql = (
            self._SYMBOL_SELECT + f"WHERE {where} ORDER BY (symbols.qualified=?) DESC, "
            "symbols.top_level DESC, files.path LIMIT ?"
        )
        with self._lock:
            rows = self._db.execute(sql, [*args, name, max(1, min(limit, 200))]).fetchall()
            return [self._symbol_row(r) for r in rows]

    def refs(self, name: str, *, root: str | Path | None = None, limit: int = 100) -> list[dict]:
        """Where *name* is used (called, constructed, imported, named as a
        type). By name only: anything else with the same name matches too."""
        short = name.rsplit(".", 1)[-1].rsplit("::", 1)[-1]
        repo_id = self._repo_id(root)
        sql = (
            "SELECT refs.name, refs.line, refs.kind, files.path, repos.name AS repo_name FROM refs "
            "JOIN files ON files.id=refs.file JOIN repos ON repos.id=files.repo "
            "WHERE (refs.name=? OR (refs.kind='import' AND (refs.name=? OR refs.name LIKE ? OR refs.name LIKE ?)))"
            + (" AND files.repo=?" if repo_id else "")
            + " ORDER BY files.path, refs.line LIMIT ?"
        )
        args: list[Any] = [short, name, f"%.{short}", f"%::{short}"] + ([repo_id] if repo_id else [])
        with self._lock:
            rows = self._db.execute(sql, [*args, max(1, min(limit, 1000))]).fetchall()
        return [
            {"path": r["path"], "line": r["line"], "kind": r["kind"], "name": r["name"], "repo": r["repo_name"]}
            for r in rows
        ]

    def outline(self, root: str | Path, path: str) -> dict[str, Any] | None:
        """A file's symbols in order, with its own doc text."""
        repo_id = self._repo_id(root)
        rel = self._relative(root, path)
        with self._lock:
            f = self._db.execute(
                "SELECT * FROM files WHERE repo=? AND path=?", (repo_id, rel)
            ).fetchone()
            if f is None:
                return None
            syms = self._db.execute(
                "SELECT * FROM symbols WHERE file=? ORDER BY start", (f["id"],)
            ).fetchall()
        return {
            "path": f["path"], "lang": f["lang"], "lines": f["lines"], "doc": f["doc"],
            "symbols": [
                {"symbol": s["qualified"], "kind": s["kind"], "lines": f"{s['start']}-{s['end']}",
                 "signature": s["signature"], **({"doc": s["doc"]} if s["doc"] else {})}
                for s in syms
            ],
        }

    @staticmethod
    def _relative(root: str | Path, path: str) -> str:
        top = gitmod.repo_root(root)
        p = Path(path)
        if p.is_absolute() and top is not None:
            try:
                return p.resolve().relative_to(top).as_posix()
            except ValueError:
                pass
        rel = p.as_posix()
        while rel.startswith("./"):
            rel = rel[2:]
        return rel

    def repo_map(self, root: str | Path, *, budget_tokens: int = 1500) -> str:
        """The repository at a glance, within about *budget_tokens*: its files
        ranked by how much the rest of the code uses what they define, each
        with its doc line and its top-level definitions."""
        info = self.repo(root)
        if info is None:
            raise ValueError(f"{root} is not inside a git repository")
        rid = info["id"]
        with self._lock:
            db = self._db
            used = {
                r[0]: r[1]
                for r in db.execute(
                    "SELECT refs.name, COUNT(DISTINCT refs.file) FROM refs JOIN files ON files.id=refs.file "
                    "WHERE files.repo=? AND refs.kind!='import' GROUP BY refs.name",
                    (rid,),
                )
            }
            files = db.execute(
                "SELECT id, path, doc, lang, lines FROM files WHERE repo=? AND lang IS NOT NULL", (rid,)
            ).fetchall()
            syms: dict[int, list[sqlite3.Row]] = {}
            for s in db.execute(
                "SELECT symbols.* FROM symbols JOIN files ON files.id=symbols.file "
                "WHERE files.repo=? ORDER BY symbols.start",
                (rid,),
            ):
                syms.setdefault(s["file"], []).append(s)

        def score(f) -> float:
            own = syms.get(f["id"], [])
            s = sum(used.get(x["name"], 0) for x in own if x["kind"] != "section")
            if f["lang"] == "markdown":
                s = 5 if f["path"].count("/") == 0 else 1
            if re.search(r"(^|/)(tests?|spec|__tests__|examples?|benchmarks?)/|_test\.|\.test\.|test_", f["path"]):
                s *= 0.2
            return s

        ranked = sorted(files, key=lambda f: (-score(f), f["path"]))
        budget = budget_tokens * 4
        head = (
            f"{info['repo']} @ {info['head'][:10] or 'no commits'}"
            f"{' (' + info['branch'] + ')' if info['branch'] else ''}: "
            f"{info['files']} files, {info['symbols']} symbols"
        )
        out = [head]
        size = len(head)
        for f in ranked:
            lines = [f["path"] + (f" — {f['doc'].split('. ')[0][:120]}" if f["doc"] else "")]
            own = [
                s for s in syms.get(f["id"], [])
                if s["top_level"] and s["kind"] != "section"
                and (not s["name"].startswith("_") or used.get(s["name"], 0) > 1)
                and (s["kind"] != "constant" or used.get(s["name"], 0) > 1)
            ]
            own.sort(key=lambda s: (-used.get(s["name"], 0), s["start"]))
            members: dict[str, list[str]] = {}
            for s in syms.get(f["id"], []):
                if not s["top_level"] and s["kind"] == "method":
                    names = members.setdefault(s["qualified"].rsplit(".", 1)[0], [])
                    if s["name"] not in names:
                        names.append(s["name"])
            for s in own[:12]:
                line = "  " + s["signature"]
                if members.get(s["qualified"]):
                    ms = [m for m in members[s["qualified"]] if not m.startswith("_") or m == "__init__"]
                    if ms:
                        line += "  [" + ", ".join(ms[:15]) + (" …" if len(ms) > 15 else "") + "]"
                lines.append(line[:300])
            block = "\n".join(lines)
            if size + len(block) + 1 > budget:
                if size + len(lines[0]) + 1 <= budget:
                    out.append(lines[0])
                    size += len(lines[0]) + 1
                continue
            out.append(block)
            size += len(block) + 1
        return "\n".join(out)

    # ------------------------------------------------------------------ anchors
    def anchor(self, root: str | Path, path: str, symbol: str | None = None) -> dict[str, str]:
        """An anchor for a memory about *path* (and *symbol* in it), as the
        code is now: what ``ZettelMemory.add(anchors=...)`` takes."""
        info = self.repo(root)
        if info is None:
            raise ValueError(f"{root} is not inside a git repository")
        rel = self._relative(root, path)
        with self._lock:
            f = self._db.execute(
                "SELECT * FROM files WHERE repo=? AND path=?", (info["id"], rel)
            ).fetchone()
            if f is None:
                raise ValueError(f"{rel} is not a file git knows in {info['repo']}")
            a = {"repo": info["repo"], "path": rel, "commit": info["head"], "blob": f["blob"]}
            if symbol:
                s = self._find_symbol(f["id"], symbol)
                if s is None:
                    raise ValueError(f"no symbol {symbol!r} in {rel}")
                a.update(symbol=s["qualified"], kind=s["kind"], body_hash=s["body_hash"],
                         lines=f"{s['start']}-{s['end']}")
        return a

    def _find_symbol(self, file_id: int, symbol: str) -> sqlite3.Row | None:
        return self._db.execute(
            "SELECT * FROM symbols WHERE file=? AND (qualified=? OR qualified LIKE ? OR name=?) "
            "ORDER BY (qualified=?) DESC, top_level DESC LIMIT 1",
            (file_id, symbol, "%." + symbol, symbol, symbol),
        ).fetchone()

    def anchor_status(self, anchor: dict[str, Any], root: str | Path | None = None) -> dict[str, str]:
        """Whether the code an anchor points at is as it was: ``current``,
        ``changed`` (edited since), ``moved`` (the symbol is now in another
        file), ``gone`` (file or symbol removed) or ``unknown`` (that
        repository is not indexed here)."""
        repo_id = None
        if root is not None:
            info = self.repo(root)
            if info is not None and info["repo"] == anchor.get("repo", info["repo"]):
                repo_id = info["id"]
        if repo_id is None and anchor.get("repo"):
            with self._lock:
                row = self._db.execute(
                    "SELECT id, root FROM repos WHERE name=? ORDER BY indexed_at DESC LIMIT 1",
                    (anchor["repo"],),
                ).fetchone()
            if row is not None:
                if Path(row["root"]).is_dir():
                    try:
                        self.refresh(row["root"])
                    except (ValueError, gitmod.GitError):
                        pass
                repo_id = row["id"]
        if repo_id is None:
            return {"status": "unknown", "detail": f"{anchor.get('repo') or 'repository'} is not indexed"}
        since = anchor.get("commit", "")[:10]
        since_txt = f" since {since}" if since else ""
        with self._lock:
            f = self._db.execute(
                "SELECT * FROM files WHERE repo=? AND path=?", (repo_id, anchor.get("path", ""))
            ).fetchone()
            sym = anchor.get("symbol")
            if f is None or (sym and self._find_symbol(f["id"], sym) is None):
                if sym:
                    moved = self._db.execute(
                        "SELECT files.path FROM symbols JOIN files ON files.id=symbols.file "
                        "WHERE files.repo=? AND symbols.qualified=? LIMIT 1",
                        (repo_id, sym),
                    ).fetchone()
                    if moved is not None:
                        return {"status": "moved", "detail": f"{sym} is now in {moved[0]}"}
                what = f"{sym} in {anchor.get('path')}" if f is not None else anchor.get("path", "")
                return {"status": "gone", "detail": f"{what} no longer exists{since_txt}"}
            if anchor.get("blob") and f["blob"] == anchor["blob"]:
                return {"status": "current", "detail": ""}
            if sym:
                s = self._find_symbol(f["id"], sym)
                if anchor.get("body_hash") and s["body_hash"] == anchor["body_hash"]:
                    return {"status": "current", "detail": ""}
                return {"status": "changed", "detail": f"{sym} changed{since_txt}"}
            if not anchor.get("blob"):
                return {"status": "current", "detail": ""}
            return {"status": "changed", "detail": f"{anchor.get('path')} changed{since_txt}"}
