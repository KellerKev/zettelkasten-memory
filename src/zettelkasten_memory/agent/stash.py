"""Import the memories of a ``stash`` server (github.com/alash3al/stash:
Postgres + pgvector) into zettel, read-only on the stash side.

Episodes (raw memories) become notes, current facts become facts,
relationships become "A —relation→ B" facts, patterns notes, goals todos,
failures notes with their lesson. Stash namespaces map to zettel ones: "/"
and anything not mapped to a repository go to ``global``; ``--map
/projects/x=~/path/to/repo`` sends a stash namespace to that repository's.
Running it again imports only what is new (each memory remembers its stash
row in ``source``)."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
from pathlib import Path
from typing import Any

from .workspace import GLOBAL, Workspace

DEFAULT_PSQL = (
    Path.home() / "DevelopmentStudio/ollama_remote_models/infra/.pixi/envs/default/bin/psql"
)
DEFAULT_MAP = {"/projects/ollama-sovereign": "~/DevelopmentStudio/ollama_remote_models"}

QUERIES = {
    "episodes": """SELECT e.id, n.slug, e.content, extract(epoch from e.occurred_at) AS t
                   FROM episodes e JOIN namespaces n ON n.id=e.namespace_id
                   WHERE e.deleted_at IS NULL ORDER BY e.id""",
    "facts": """SELECT f.id, n.slug, f.content, extract(epoch from f.valid_from) AS t, f.confidence
                FROM facts f JOIN namespaces n ON n.id=f.namespace_id
                WHERE f.deleted_at IS NULL AND (f.valid_until IS NULL OR f.valid_until > now())
                ORDER BY f.id""",
    "relationships": """SELECT r.id, n.slug,
                          r.from_entity || ' —' || r.relation_type || '→ ' || r.to_entity AS content,
                          extract(epoch from r.created_at) AS t, r.confidence
                        FROM relationships r JOIN namespaces n ON n.id=r.namespace_id
                        WHERE r.deleted_at IS NULL ORDER BY r.id""",
    "patterns": """SELECT p.id, n.slug, p.content, extract(epoch from p.created_at) AS t, p.confidence
                   FROM patterns p JOIN namespaces n ON n.id=p.namespace_id
                   WHERE p.deleted_at IS NULL ORDER BY p.id""",
    "goals": """SELECT g.id, n.slug, g.content || coalesce(E'\\n' || nullif(g.notes, ''), '') AS content,
                  extract(epoch from g.created_at) AS t
                FROM goals g JOIN namespaces n ON n.id=g.namespace_id
                WHERE g.deleted_at IS NULL AND g.status='active' ORDER BY g.id""",
    "failures": """SELECT f.id, n.slug, f.content || coalesce(E'\\nWhy: ' || nullif(f.reason, ''), '')
                     || coalesce(E'\\nLesson: ' || nullif(f.lesson, ''), '') AS content,
                     extract(epoch from f.created_at) AS t
                   FROM failures f JOIN namespaces n ON n.id=f.namespace_id
                   WHERE f.deleted_at IS NULL ORDER BY f.id""",
}
KIND = {"episodes": "note", "facts": "fact", "relationships": "fact", "patterns": "note",
        "goals": "todo", "failures": "note"}


def fetch(psql: str, dsn: dict[str, str]) -> dict[str, list[dict[str, Any]]]:
    """Every table's rows, through psql, in a read-only transaction."""
    env = {**os.environ, "PGOPTIONS": "-c default_transaction_read_only=on"}
    out = {}
    for table, sql in QUERIES.items():
        q = f"SELECT coalesce(json_agg(row_to_json(x)), '[]') FROM ({sql}) x"
        proc = subprocess.run(
            [psql, "-h", dsn["host"], "-p", dsn["port"], "-U", dsn["user"], "-d", dsn["db"],
             "-X", "-A", "-t", "-v", "ON_ERROR_STOP=1", "-c", q],
            capture_output=True, text=True, timeout=60, env=env,
        )
        if proc.returncode != 0:
            raise RuntimeError(f"reading stash {table} failed: {proc.stderr.strip()}")
        out[table] = json.loads(proc.stdout.strip() or "[]")
    return out


def import_stash(
    ws: Workspace,
    *,
    psql: str | None = None,
    dsn: dict[str, str] | None = None,
    mapping: dict[str, str] | None = None,
    dry_run: bool = False,
    rows: dict[str, list[dict[str, Any]]] | None = None,
) -> dict[str, Any]:
    if rows is None:
        exe = psql or (str(DEFAULT_PSQL) if DEFAULT_PSQL.exists() else shutil.which("psql"))
        if not exe:
            raise RuntimeError("psql not found; pass --psql")
        rows = fetch(exe, dsn or {"host": "127.0.0.1", "port": "55432", "user": "stash", "db": "stash"})
    namespaces: dict[str, str] = {}
    for slug, path in {**DEFAULT_MAP, **(mapping or {})}.items():
        repo = ws.repo(os.path.expanduser(path))
        if repo is not None:
            namespaces[slug] = repo.namespace

    def ns_of(slug: str) -> str:
        best = max((s for s in namespaces if slug == s or slug.startswith(s.rstrip("/") + "/")),
                   key=len, default=None)
        return namespaces[best] if best else GLOBAL

    report: dict[str, Any] = {"imported": [], "skipped": 0, "dry_run": dry_run}
    with ws.session() as mem:
        have_sources = {z.source for z in mem._zettels.values() if z.source.startswith("stash:")}
        have_text = {(z.namespace, z.content.strip()) for z in mem._zettels.values()}
        for table, items in rows.items():
            for r in items:
                source = f"stash:{table}/{r['id']}"
                ns = ns_of(r.get("slug") or "/")
                text = (r.get("content") or "").strip()
                if not text or source in have_sources or (ns, text) in have_text:
                    report["skipped"] += 1
                    continue
                have_text.add((ns, text))
                kind = KIND[table]
                report["imported"].append({"from": source, "to": ns, "kind": kind, "content": text[:160]})
                if dry_run:
                    continue
                meta = {"kind": kind, "stash_namespace": r.get("slug") or "/"}
                if r.get("confidence") is not None:
                    meta["confidence"] = str(round(float(r["confidence"]), 3))
                if kind == "todo":
                    meta["status"] = "open"
                mem.add(
                    text, namespace=ns, metadata=meta, tags={kind, "stash"},
                    importance=0.5, source=source, trust="agent", recorded_by="stash-import",
                    valid_from=float(r["t"]) if r.get("t") else None,
                )
    return report
