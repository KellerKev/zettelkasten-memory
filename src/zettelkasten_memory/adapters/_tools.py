"""Shared memory-tool implementations for the MCP and SMCP server adapters.

Both servers expose the same tools (``TOOL_SPECS``); the bodies live here so the two
protocol layers stay thin and identical in behavior.  Every function takes an
explicit keyword-only *namespace* — the server derives it from its own binding
(process-level for stdio MCP, authenticated identity for SMCP), never from a
client-supplied parameter.
"""

from __future__ import annotations

import json
import logging
import os
from typing import Any

import contextlib
from typing import Iterator

from zettelkasten_memory.backends import EmbeddingBackend, TfidfBackend, embed_fn_of
from zettelkasten_memory.core import ZettelMemory

logger = logging.getLogger(__name__)

ENV_NAMESPACE = "ZETTEL_NAMESPACE"
ENV_MAX_CONTENT = "ZETTEL_MAX_CONTENT_BYTES"
ENV_MAX_METADATA = "ZETTEL_MAX_METADATA_BYTES"

# Upper bounds on client-controlled numeric inputs, so a single request cannot
# force an unbounded result set or graph traversal.
MAX_LIMIT = 100
MAX_DEPTH = 6


def build_backend(
    provider: str | None,
    model: str | None = None,
    account: str | None = None,
    base_url: str | None = None,
    compression: bool = False,
    backend_type: str = "hybrid",
    faiss_index: str = "flat",
):
    """Construct a search backend from server options.

    *backend_type* selects how the provider's embeddings are indexed:

    - ``"hybrid"`` (default): ``HybridBackend`` fusing TF-IDF + embeddings
      (RRF); measured best first stage on LoCoMo (see the guide).
    - ``"embedding"``: brute-force in-memory ``EmbeddingBackend``.
    - ``"faiss"``: ``FaissBackend`` (``faiss_index`` = ``"flat"``|``"hnsw"``).

    With no provider (``tfidf``/None) a plain ``TfidfBackend`` is returned and
    *backend_type* is ignored. Credentials are read from environment variables
    by the providers themselves; secrets are never accepted as parameters here.
    """
    if provider is None or provider == "tfidf":
        return TfidfBackend()

    from zettelkasten_memory.providers import get_provider

    kwargs: dict[str, Any] = {}
    if model:
        kwargs["model"] = model
    if account and provider in ("snowflake", "cortex"):
        kwargs["account"] = account
    if base_url and provider in ("ollama", "malgra", "openai-compat"):
        kwargs["base_url"] = base_url

    embed_fn = get_provider(provider, **kwargs)

    if backend_type == "faiss":
        from zettelkasten_memory.backends import FaissBackend

        return FaissBackend(embed_fn=embed_fn, index=faiss_index)

    compressor = None
    if compression:
        from zettelkasten_memory.compression import TurboQuantCompressor

        compressor = TurboQuantCompressor()
    embedding = EmbeddingBackend(embed_fn=embed_fn, compressor=compressor)
    if backend_type == "hybrid":
        from zettelkasten_memory.backends import HybridBackend

        return HybridBackend(embedding=embedding)
    return embedding


def build_reranker(name: str | None, model: str | None = None, base_url: str | None = None):
    """A reranker from server options (None: no reranking)."""
    if not name or name == "none":
        return None
    from zettelkasten_memory.rerank import get_reranker

    kwargs: dict[str, Any] = {}
    if model:
        kwargs["model"] = model
    if base_url:
        kwargs["base_url"] = base_url
    return get_reranker(name, **kwargs)


_embed_fn_of = embed_fn_of  # kept for callers of the old private name


def build_memory(
    persist_path: str | None,
    backend=None,
    *,
    camouflage=None,
    reranker=None,
    rerank_depth: int | None = None,
) -> ZettelMemory:
    """Create (or load) the ZettelMemory instance a server operates on.

    A missing store file starts fresh; any other load failure (corrupt JSON,
    wrong encryption key, unreadable file) raises instead of silently booting
    an empty memory that would overwrite the store on the next persist.
    """
    size_kwargs = {}
    if os.environ.get(ENV_MAX_CONTENT):
        size_kwargs["max_content_bytes"] = int(os.environ[ENV_MAX_CONTENT])
    if os.environ.get(ENV_MAX_METADATA):
        size_kwargs["max_metadata_bytes"] = int(os.environ[ENV_MAX_METADATA])

    if persist_path:
        try:
            # The embedding function cannot be saved with a store, so a restored
            # backend gets the configured one back: its saved vectors are kept
            # (nothing is embedded again) and it can embed queries and new
            # memories. Without this, every search after a restart failed for
            # hybrid and FAISS stores.
            mem = ZettelMemory.load(
                persist_path, camouflage=camouflage, embed_fn=_embed_fn_of(backend)
            )
            for attr, value in size_kwargs.items():
                setattr(mem, attr, value)
            if backend is not None and type(mem._backend) is not type(backend):
                from zettelkasten_memory.backends import HybridBackend

                if isinstance(backend, HybridBackend) and isinstance(mem._backend, EmbeddingBackend):
                    # an embedding store, now served hybrid (the default since
                    # 0.11): keep its vectors, build only the local keyword half
                    mem._backend = HybridBackend(
                        embedding=mem._backend,
                        tfidf_weight=backend.tfidf_weight,
                        embedding_weight=backend.embedding_weight,
                        rrf_k=backend.rrf_k,
                    )
                    mem._backend._tfidf.needs_rebuild = True
                else:
                    # another kind of index: use the configured one and index
                    # everything again
                    mem._backend = backend
                    mem._backend.needs_rebuild = True
            return _with_reranker(mem, reranker, rerank_depth)
        except FileNotFoundError:
            logger.info("no store at %s, starting fresh", persist_path)
        except (json.JSONDecodeError, KeyError, ValueError, OSError) as exc:
            raise RuntimeError(f"corrupt or unreadable memory store at {persist_path}") from exc

    return _with_reranker(
        ZettelMemory(backend=backend, camouflage=camouflage, **size_kwargs), reranker, rerank_depth
    )


def _with_reranker(mem: ZettelMemory, reranker, rerank_depth: int | None) -> ZettelMemory:
    if reranker is not None:
        mem.reranker = reranker
    if rerank_depth:
        mem.rerank_depth = int(rerank_depth)
    return mem


def persist_memory(
    mem: ZettelMemory, persist_path: str | None, encrypt: bool | str = "auto"
) -> None:
    if persist_path:
        mem.save(persist_path, encrypt=encrypt)


@contextlib.contextmanager
def session(
    mem: ZettelMemory, persist_path: str | None, encrypt: bool | str = "auto"
) -> Iterator[ZettelMemory]:
    """Run one tool call against the shared store.

    With a store file this is ``mem.transaction``: the call holds the file's
    lock, first re-reads the store if another process (a second editor
    session's MCP server, a LangGraph worker, ...) wrote it, and saves on the
    way out if it added or deleted anything. Without one it only serialises
    threads. Either way two agents writing at once cannot lose each other's
    memories."""
    if not persist_path:
        with mem._lock:
            yield mem
        return
    with mem.transaction(persist_path, encrypt=encrypt):
        yield mem


# ------------------------------------------------------------------
# Tool bodies (shared by MCP and SMCP)
# ------------------------------------------------------------------


def parse_time(value: Any) -> float | None:
    """A tool's time argument: Unix seconds, or an ISO 8601 date/time
    ("2026-12-31", "2026-12-31T18:00:00+01:00"; no zone means UTC). None/""
    is None. Raises ValueError otherwise."""
    if value is None or value == "":
        return None
    if isinstance(value, bool):
        raise ValueError("a time must be Unix seconds or an ISO 8601 date")
    if isinstance(value, (int, float)):
        return float(value)
    text = str(value).strip()
    try:
        return float(text)
    except ValueError:
        pass
    from datetime import datetime, timezone

    try:
        dt = datetime.fromisoformat(text.replace("Z", "+00:00"))
    except ValueError as exc:
        raise ValueError(f"not a time: {text!r} (use ISO 8601 or Unix seconds)") from exc
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.timestamp()


def _row(z, score: float | None = None) -> dict[str, Any]:
    """A memory as tools return it: content, provenance and time status."""
    row: dict[str, Any] = {"id": z.id, "content": z.content}
    if score is not None:
        row["score"] = round(float(score), 4)
    row.update(
        tags=sorted(z.tags),
        metadata=dict(z.metadata or {}),
        connections=len(z.connections),
        status=z.status(),
        created_at=z.created_at,
    )
    for name in ("valid_from", "valid_until", "supersedes", "superseded_by",
                 "source", "trust", "recorded_by"):
        value = getattr(z, name)
        if value not in (None, ""):
            row[name] = value
    if z.source_text:
        row["has_source_text"] = True  # the original is returned by memory_get
    return row


def store(
    mem: ZettelMemory,
    content: str,
    tags: list[str] | None = None,
    importance: float = 0.5,
    metadata: dict[str, str] | None = None,
    content_type: str = "text",
    search_text: str | None = None,
    supersedes: str | None = None,
    valid_from: Any = None,
    valid_until: Any = None,
    source: str | None = None,
    source_text: str | None = None,
    trust: str | None = None,
    *,
    namespace: str,
    recorded_by: str = "",
) -> dict[str, Any]:
    """Store a memory. *recorded_by* comes from the server (who the caller
    authenticated as), never from the tool arguments."""
    zettel = mem.add(
        content,
        tags=set(tags) if tags else None,
        importance=importance,
        metadata=metadata or {},
        namespace=namespace,
        content_type=content_type or "text",
        search_text=search_text,
        supersedes=supersedes or None,
        valid_from=parse_time(valid_from),
        valid_until=parse_time(valid_until),
        source=str(source or ""),
        source_text=str(source_text or ""),
        trust=str(trust or ""),
        recorded_by=recorded_by,
    )
    result: dict[str, Any] = {
        "id": zettel.id,
        "connections": sorted(zettel.connections),
        "tags": sorted(zettel.tags),
    }
    if zettel.supersedes:
        result["supersedes"] = zettel.supersedes
    similar = mem.similar_current(zettel.id)
    if similar:
        # looks like the same fact as these current memories: if this replaces
        # one, store again with supersedes=<id> (or delete the duplicate)
        result["possibly_outdated"] = [
            {"id": cid, "similarity": round(sim, 3), "content": mem.get(cid, namespace=namespace).content}
            for cid, sim in similar
        ]
    return result


def search(
    mem: ZettelMemory,
    query: str,
    limit: int = 5,
    content_type: str | None = None,
    as_of: Any = None,
    include_history: bool = False,
    trust: list[str] | None = None,
    *,
    namespace: str,
) -> list[dict[str, Any]]:
    limit = max(1, min(int(limit), MAX_LIMIT))
    results = mem.search(
        query,
        limit=limit,
        namespace=namespace,
        content_type=content_type,
        as_of=parse_time(as_of),
        include_history=bool(include_history),
        trust=trust if trust else None,
    )
    return [_row(r.zettel, r.score) for r in results]


def history(mem: ZettelMemory, memory_id: str, *, namespace: str) -> list[dict[str, Any]]:
    """Every version of the fact *memory_id* belongs to, oldest first."""
    return [_row(z) for z in mem.history(memory_id, namespace=namespace)]


def get(mem: ZettelMemory, memory_id: str, *, namespace: str) -> dict[str, Any]:
    z = mem.get(memory_id, namespace=namespace)
    if z is None:
        return {"error": "Memory not found"}
    return {**z.to_dict(), "status": z.status()}


def delete(mem: ZettelMemory, memory_id: str, *, namespace: str) -> dict[str, Any]:
    return {"deleted": mem.delete(memory_id, namespace=namespace)}


def connections(
    mem: ZettelMemory, memory_id: str, depth: int = 1, *, namespace: str
) -> list[dict[str, Any]]:
    depth = max(1, min(int(depth), MAX_DEPTH))
    connected = mem.get_connected(memory_id, depth=depth, namespace=namespace)
    return [{"id": z.id, "content": z.content, "tags": sorted(z.tags)} for z in connected]


def stats(mem: ZettelMemory, *, namespace: str) -> dict[str, Any]:
    # Scoped to the caller's namespace: never expose other tenants' names,
    # counts, or the global totals (see ZettelMemory.namespace_stats).
    return mem.namespace_stats(namespace)


def clear(mem: ZettelMemory, confirm: bool = False, *, namespace: str) -> dict[str, Any]:
    """Delete every memory of the namespace. Nothing happens unless *confirm* is true."""
    with mem._lock:
        ids = [z.id for z in list(mem._zettels.values()) if z.namespace == namespace]
        if not confirm:
            return {"deleted": 0, "would_delete": len(ids), "confirm": False}
        deleted = mem._delete_many(ids, namespace=namespace)
    return {"deleted": deleted, "confirm": True}


def erase(
    mem: ZettelMemory,
    written_by: str | None = None,
    contains: str | None = None,
    tags: list[str] | None = None,
    dry_run: bool = True,
    *,
    namespace: str,
) -> dict[str, Any]:
    """Erase the namespace's memories written by *written_by* (their
    ``author`` metadata) and/or mentioning *contains* (and carrying all
    *tags*): the right-to-be-forgotten request. Their links and index vectors
    go with them. Dry run by default. (Not called ``author``: on the SMCP
    server that parameter is how a trusted front end names its caller.)"""
    if not (written_by or contains or tags):
        raise ValueError("give written_by, contains or tags")
    result = mem.delete_where(
        namespace=namespace,
        author=written_by or None,
        contains=contains or None,
        tags=set(tags) if tags else None,
        dry_run=bool(dry_run),
    )
    result.pop("namespace", None)
    return result


MAX_GRAPH_NODES = 500
LABEL_CHARS = 120


def graph(
    mem: ZettelMemory, max_nodes: int = 200, top: int = 10, *, namespace: str
) -> dict[str, Any]:
    """The namespace's link graph and what is used most, as data for a viewer.

    Read-only: unlike a search, looking at the graph does not count as an access
    and does not reinforce anything. Capped at *max_nodes*, keeping the
    most-connected memories; ``truncated`` says whether the cap cut anything."""
    max_nodes = max(1, min(int(max_nodes), MAX_GRAPH_NODES))
    top = max(0, min(int(top), MAX_LIMIT))
    nodes, edges = mem._graph_nodes_edges(namespace, max_nodes)
    total = mem.namespace_stats(namespace)["total_zettels"]

    def row(z) -> dict[str, Any]:
        text = (z.content or "").strip().replace("\n", " ")
        return {
            "id": z.id,
            "label": text[:LABEL_CHARS] + ("…" if len(text) > LABEL_CHARS else ""),
            "tags": sorted(z.tags),
            "content_type": z.content_type,
            "importance": round(float(z.importance), 4),
            "access_count": int(z.access_count),
            "created_at": z.created_at,
            "accessed_at": z.accessed_at,
            "connections": len(z.connections),
            "author": str((z.metadata or {}).get("author") or ""),
            "status": z.status(),
            "superseded_by": z.superseded_by,
        }

    rows = [row(z) for z in nodes]
    most_used = sorted(rows, key=lambda r: (r["access_count"], r["accessed_at"]), reverse=True)
    return {
        "namespace": namespace,
        "total": total,
        "truncated": total > len(rows),
        "nodes": rows,
        "edges": [list(e) for e in edges],
        "most_used": [r for r in most_used if r["access_count"] > 0][:top],
    }


def reflect(mem: ZettelMemory, topic: str, limit: int = 10, *, namespace: str) -> dict[str, Any]:
    """Gather what memory knows about *topic* for the agent to summarize.

    Returns the provenance-wrapped context plus the top matching memories with
    their tags and connectivity — the calling agent does the actual summary.
    """
    limit = max(1, min(int(limit), MAX_LIMIT))
    results = mem.search(topic, limit=limit, namespace=namespace)
    context = mem.get_context(topic, limit=limit, max_tokens=2000, namespace=namespace)
    return {
        "topic": topic,
        "found": len(results),
        "context": context,
        "memories": [
            {
                "id": r.zettel.id,
                "content": r.zettel.content,
                "tags": sorted(r.zettel.tags),
                "connections": len(r.zettel.connections),
                "score": round(float(r.score), 4),
            }
            for r in results
        ],
    }


def prune(
    mem: ZettelMemory,
    max_age_days: float | None = None,
    min_importance: float | None = None,
    limit: int = 20,
    dry_run: bool = True,
    *,
    namespace: str,
) -> dict[str, Any]:
    """Find (and optionally delete) stale, low-value memories in the namespace.

    Dry run by default — reports candidates without deleting. Pass
    ``dry_run=False`` to delete them.
    """
    return mem.prune(
        namespace=namespace,
        max_age_days=max_age_days,
        min_importance=min_importance,
        limit=max(1, min(int(limit), MAX_LIMIT)),
        dry_run=bool(dry_run),
    )


# SMCP capability descriptions (JSON-schema-flavored, mirrors the MCP tools)
TOOL_SPECS: dict[str, dict[str, Any]] = {
    "memory_store": {
        "description": (
            "Store a new memory. Returns its ID, and possibly_outdated: current memories "
            "that look like the same fact. If the new memory replaces an earlier one, "
            "pass supersedes=<its id>: the old one is kept as history but no longer "
            "returned by searches. Say where it came from: source, source_text (the "
            "original, when content is a summary), trust (user | agent | tool | external)."
        ),
        "parameters": {
            "content": {"type": "string", "required": True},
            "tags": {"type": "array", "items": "string"},
            "importance": {"type": "number", "default": 0.5},
            "metadata": {"type": "object"},
            "content_type": {"type": "string", "default": "text"},
            "search_text": {"type": "string"},
            "supersedes": {"type": "string"},
            "valid_from": {"type": "string", "description": "ISO 8601 or Unix seconds"},
            "valid_until": {"type": "string", "description": "ISO 8601 or Unix seconds"},
            "source": {"type": "string"},
            "source_text": {"type": "string"},
            "trust": {"type": "string", "enum": ["user", "agent", "tool", "external"]},
        },
    },
    "memory_search": {
        "description": (
            "Search memories by semantic similarity. Returns current memories only, "
            "unless as_of (what held at that time) or include_history is given; trust "
            "limits results to those trust levels."
        ),
        "parameters": {
            "query": {"type": "string", "required": True},
            "limit": {"type": "integer", "default": 5},
            "content_type": {"type": "string"},
            "as_of": {"type": "string", "description": "ISO 8601 or Unix seconds"},
            "include_history": {"type": "boolean", "default": False},
            "trust": {"type": "array", "items": "string"},
        },
    },
    "memory_history": {
        "description": "Every version of a fact, oldest first: what it replaced and what replaced it.",
        "parameters": {"memory_id": {"type": "string", "required": True}},
    },
    "memory_get": {
        "description": "Get a specific memory by its ID.",
        "parameters": {"memory_id": {"type": "string", "required": True}},
    },
    "memory_delete": {
        "description": "Delete a memory by ID. Also cleans up connections.",
        "parameters": {"memory_id": {"type": "string", "required": True}},
    },
    "memory_connections": {
        "description": "Get memories connected to the given one (graph traversal).",
        "parameters": {
            "memory_id": {"type": "string", "required": True},
            "depth": {"type": "integer", "default": 1},
        },
    },
    "memory_stats": {
        "description": "Get memory statistics — counts, connections, index state.",
        "parameters": {},
    },
    "memory_clear": {
        "description": (
            "Delete every memory of this namespace. Does nothing unless confirm=true; "
            "without it, reports how many would be deleted."
        ),
        "parameters": {"confirm": {"type": "boolean", "default": False}},
    },
    "memory_graph": {
        "description": (
            "The link graph of this memory and what is used most, as data for a "
            "viewer: nodes, edges and the most accessed memories. Read-only."
        ),
        "parameters": {
            "max_nodes": {"type": "integer", "default": 200},
            "top": {"type": "integer", "default": 10},
        },
    },
    "memory_reflect": {
        "description": (
            "Gather what memory knows about a topic (context + top memories) "
            "for you to summarize. Read-only."
        ),
        "parameters": {
            "topic": {"type": "string", "required": True},
            "limit": {"type": "integer", "default": 10},
        },
    },
    "memory_prune": {
        "description": (
            "Find (and optionally delete) stale, low-value memories. Dry run by "
            "default; set dry_run=false to delete."
        ),
        "parameters": {
            "max_age_days": {"type": "number"},
            "min_importance": {"type": "number"},
            "limit": {"type": "integer", "default": 20},
            "dry_run": {"type": "boolean", "default": True},
        },
    },
    "memory_erase": {
        "description": (
            "Erase every memory of this namespace written by someone (written_by) "
            "and/or mentioning a text (contains: a person's name or email), with "
            "their links. Dry run by default; set dry_run=false to delete."
        ),
        "parameters": {
            "written_by": {"type": "string"},
            "contains": {"type": "string"},
            "tags": {"type": "array", "items": "string"},
            "dry_run": {"type": "boolean", "default": True},
        },
    },
}
