"""Fold Claude Code's own memory files into zettel.

Claude Code keeps per-project memories as markdown files with a small front
matter (``name``, ``description``, ``type``: user, feedback, project or
reference) in ``~/.claude/projects/<project>/memory/``. This imports them:

- ``user`` (who the user is) -> a global fact
- ``feedback`` (how the user wants work done) -> a global preference
- ``project`` -> a fact in the project's repository namespace (global when the
  project is not a git repository)
- ``reference`` (pointers to outside resources) -> a note, same scoping
- no type -> a note, same scoping

``[[name]]`` links between memories become zettel links. Running it again
imports what is new, replaces a memory whose file changed (the old version
stays as history) and deletes one whose file Claude deleted. The Claude Code
SessionStart hook runs it for the project a session starts in, so memories
Claude writes keep flowing into zettel.
"""

from __future__ import annotations

import hashlib
import re
from pathlib import Path
from typing import Any

from .workspace import GLOBAL, Workspace

PROJECTS = Path.home() / ".claude" / "projects"
TYPE_MAP = {  # type -> (kind, global?)
    "user": ("fact", True),
    "feedback": ("preference", True),
    "project": ("fact", False),
    "reference": ("note", False),
}
SOURCE = "claude-memory:"
_LINK = re.compile(r"\[\[([^\]|#]+)(?:[|#][^\]]*)?\]\]")
_POINTER = re.compile(r"^\s*-\s*\[([^\]]+)\]\(([^)]+)\)\s*(?:[—-]+\s*(.*))?$")


def project_dir(slug: str, root: Path = Path("/")) -> Path | None:
    """The directory a Claude Code project folder name stands for. Claude
    replaces every character that is not a letter or digit with '-', so the
    name is matched against the file system one directory at a time."""
    want = slug.lstrip("-")

    def norm(name: str) -> str:
        return re.sub(r"[^A-Za-z0-9]", "-", name)

    def walk(base: Path, rest: str) -> Path | None:
        if not rest:
            return base
        try:
            entries = sorted((e for e in base.iterdir() if e.is_dir()), key=lambda e: -len(e.name))
        except OSError:
            return None
        for e in entries:
            n = norm(e.name)
            if rest == n:
                return e
            if rest.startswith(n + "-"):
                found = walk(e, rest[len(n) + 1 :])
                if found is not None:
                    return found
        return None

    return walk(root, want)


def _tail(slug: str) -> str:
    """'-Users-kevin-DevelopmentStudio-orca-code' -> 'orca-code'."""
    tail = re.sub(r"^Users-[^-]+-", "", slug.lstrip("-"))
    tail = re.sub(r"^(DevelopmentStudio|Documents|Projects|src|code)-", "", tail)
    return tail.lower() or "unknown"


def _unquote(value: str) -> str:
    if len(value) >= 2 and value[0] == value[-1] and value[0] in "\"'":
        value = value[1:-1]
        if value and value[0] != "'":
            value = value.replace('\\"', '"')
    return value


def parse(text: str) -> tuple[dict[str, str], str]:
    """Front matter (flat keys, plus those nested under ``metadata:``) and body."""
    meta: dict[str, str] = {}
    if not text.startswith("---"):
        return meta, text.strip()
    end = text.find("\n---", 3)
    if end < 0:
        return meta, text.strip()
    for line in text[3:end].splitlines():
        m = re.match(r"^\s*([A-Za-z_][\w-]*):\s*(.*?)\s*$", line)
        if m and m.group(2):
            meta.setdefault(m.group(1), _unquote(m.group(2)))
    return meta, text[end + 4 :].strip()


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()[:16]


def collect(projects: Path | None = None, only: Path | None = None) -> tuple[list[dict[str, Any]], set[str]]:
    """Every memory file (and every index line whose file is missing, the
    only place that knowledge is left), with where it belongs; and the
    project folders looked at."""
    projects = projects or PROJECTS
    items: list[dict[str, Any]] = []
    scanned: set[str] = set()
    if only is not None:  # the folder Claude Code names after that directory, directly
        d = projects / re.sub(r"[^A-Za-z0-9]", "-", str(only.resolve())) / "memory"
        dirs = [d] if d.is_dir() else []
    else:
        dirs = sorted(projects.glob("*/memory")) if projects.exists() else []
    for mdir in dirs:
        slug = mdir.parent.name
        path = only.resolve() if only is not None else project_dir(slug)
        scanned.add(slug)
        for f in sorted(mdir.glob("*.md")):
            text = f.read_text(errors="replace")
            if f.name == "MEMORY.md":
                for line in text.splitlines():
                    m = _POINTER.match(line)
                    if m and not (mdir / m.group(2)).exists() and m.group(3):
                        items.append({
                            "slug": slug, "project": path, "file": f"MEMORY.md#{m.group(2)}",
                            "meta": {"name": m.group(1)}, "body": f"{m.group(1)}: {m.group(3)}",
                            "sha": _sha(line),
                        })
                continue
            meta, body = parse(text)
            items.append({"slug": slug, "project": path, "file": f.name, "meta": meta,
                          "body": body, "sha": _sha(text)})
    return items, scanned


def import_claude_memory(ws: Workspace, *, projects: Path | None = None, only: Path | None = None,
                         dry_run: bool = False) -> dict[str, Any]:
    items, scanned = collect(projects, only)
    report: dict[str, Any] = {"added": [], "updated": [], "deleted": [], "unchanged": 0,
                              "dry_run": dry_run}
    repos: dict[Path, Any] = {}
    plan = []
    for it in items:
        kind, is_global = TYPE_MAP.get(it["meta"].get("type", ""), ("note", False))
        ns = GLOBAL
        if not is_global:
            if it["project"] is None:  # the directory is gone: keep its memories apart anyway
                ns = "repo:local/" + _tail(it["slug"])
            else:
                if it["project"] not in repos:
                    repos[it["project"]] = ws.project(it["project"])
                repo = repos[it["project"]]
                if repo is not None:
                    ns = repo.namespace
        name = it["meta"].get("name", "")
        desc = it["meta"].get("description", "")
        head = name + (f": {desc}" if desc and desc not in it["body"] else "")
        content = (f"{head}\n\n{it['body']}" if head and head not in it["body"] else it["body"]).strip()
        cap = ws.mem.max_content_bytes - 512
        if len(content.encode()) > cap:
            content = content.encode()[:cap].decode(errors="ignore") + "\n…"
        plan.append((it, kind, ns, content))

    with ws.session() as mem:
        # the latest version of each imported file, whatever became of it: one
        # closed by hand (merged into another memory, done) or moved to another
        # namespace stays as it is until its file changes
        mine: dict[str, Any] = {}
        versions: dict[str, list[str]] = {}
        for z in mem._zettels.values():
            if not z.source.startswith(SOURCE):
                continue
            versions.setdefault(z.source, []).append(z.id)
            if not z.superseded_by and (z.source not in mine or z.created_at > mine[z.source].created_at):
                mine[z.source] = z
        ids_by_name: dict[tuple[str, str], str] = {}
        seen_sources = set()
        for it, kind, ns, content in plan:
            source = f"{SOURCE}{it['slug']}/{it['file']}"
            seen_sources.add(source)
            old = mine.get(source)
            if old is not None and (old.metadata or {}).get("sha") == it["sha"]:
                report["unchanged"] += 1
                ids_by_name[(it["slug"], it["meta"].get("name", ""))] = old.id
                ids_by_name[(it["slug"], it["file"].removesuffix(".md"))] = old.id
                continue
            entry = {"file": source.removeprefix(SOURCE), "to": ns, "kind": kind}
            report["updated" if old is not None else "added"].append(entry)
            if dry_run:
                continue
            meta = {"kind": kind, "origin": "claude-memory", "sha": it["sha"],
                    "project": str(it["project"] or "")}
            if it["meta"].get("type"):
                meta["claude_type"] = it["meta"]["type"]
            kw = dict(metadata=meta, tags={kind, "claude-memory"}, importance=0.7,
                      source=source, trust="agent", recorded_by="claude-code")
            if old is not None:
                z = mem.supersede(old.id, content, **kw)
            else:
                z = mem.add(content, namespace=ns, **kw)
            ids_by_name[(it["slug"], it["meta"].get("name", ""))] = z.id
            ids_by_name[(it["slug"], it["file"].removesuffix(".md"))] = z.id
        # files Claude deleted (only in the projects looked at)
        gone = [z for s, z in mine.items()
                if s not in seen_sources and s[len(SOURCE):].split("/", 1)[0] in scanned]
        for z in gone:
            report["deleted"].append({"file": z.source.removeprefix(SOURCE), "from": z.namespace})
        if gone and not dry_run:  # every version of it
            mem.delete_many([i for z in gone for i in versions[z.source]], namespace=None)
        # [[name]] links, within a project
        if not dry_run:
            for it, _kind, _ns, _content in plan:
                src = ids_by_name.get((it["slug"], it["file"].removesuffix(".md")))
                for target in _LINK.findall(it["body"]):
                    dst = ids_by_name.get((it["slug"], target.strip()))
                    if src and dst and src != dst:
                        # links stay inside a namespace: across (repo <-> global) there is none
                        mem.link(src, dst, namespace=None)
    return report

