"""Integration tests for the MCP server adapter.

Tests the MCP tools end-to-end — TF-IDF (default) and Ollama (real embeddings).
"""

from __future__ import annotations

import json

import pytest

try:
    from mcp.server.mcpserver import MCPServer

    _HAS_MCP = True
except ImportError:
    _HAS_MCP = False

pytestmark = pytest.mark.skipif(not _HAS_MCP, reason="mcp package not installed")

from zettelkasten_memory.adapters._tools import build_backend
from zettelkasten_memory.adapters.mcp_server import create_mcp_server
from zettelkasten_memory.backends import EmbeddingBackend, TfidfBackend

# ------------------------------------------------------------------
# Helpers
# ------------------------------------------------------------------


@pytest.fixture
def mcp_server(tmp_path):
    """MCP server with default TF-IDF backend."""
    persist = str(tmp_path / "test_memory.json")
    return create_mcp_server(persist_path=persist, name="test-zettel")


@pytest.fixture
def mcp_server_ollama(tmp_path, ollama_embed_fn):
    """MCP server with real local embeddings."""
    persist = str(tmp_path / "ollama_memory.json")
    backend = EmbeddingBackend(embed_fn=ollama_embed_fn)
    return create_mcp_server(persist_path=persist, name="test-zettel-ollama", backend=backend)


@pytest.fixture
def mcp_server_compressed(tmp_path, ollama_embed_fn):
    """MCP server with real local embeddings + TurboQuant compression."""
    from zettelkasten_memory.compression import TurboQuantCompressor

    persist = str(tmp_path / "compressed_memory.json")
    backend = EmbeddingBackend(embed_fn=ollama_embed_fn, compressor=TurboQuantCompressor())
    return create_mcp_server(persist_path=persist, name="test-zettel-compressed", backend=backend)


async def call_tool(server: MCPServer, name: str, arguments: dict | None = None) -> str:
    """Call an MCP tool and return the text content."""
    result = await server.call_tool(name, arguments or {})
    return result.content[0].text


# ------------------------------------------------------------------
# build_backend tests
# ------------------------------------------------------------------


def test_build_backend_default():
    assert isinstance(build_backend(None), TfidfBackend)


def test_build_backend_tfidf():
    assert isinstance(build_backend("tfidf"), TfidfBackend)


def _embedding_half(backend):
    """The EmbeddingBackend inside the default (hybrid) backend."""
    from zettelkasten_memory.backends import HybridBackend

    assert isinstance(backend, HybridBackend)
    assert isinstance(backend._embedding, EmbeddingBackend)
    return backend._embedding


def test_build_backend_ollama():
    backend = build_backend("ollama", model="nomic-embed-text")
    _embedding_half(backend)  # hybrid is the default with a provider
    assert isinstance(build_backend("ollama", backend_type="embedding"), EmbeddingBackend)


def test_build_backend_ollama_compressed():
    assert _embedding_half(build_backend("ollama", compression=True))._compressor is not None
    plain = build_backend("ollama", compression=True, backend_type="embedding")
    assert plain._compressor is not None


def test_build_backend_hybrid():
    from zettelkasten_memory.backends import HybridBackend

    backend = build_backend("ollama", backend_type="hybrid")
    assert isinstance(backend, HybridBackend)


def test_build_backend_faiss():
    pytest.importorskip("faiss")
    from zettelkasten_memory.backends import FaissBackend

    backend = build_backend("ollama", backend_type="faiss", faiss_index="hnsw")
    assert isinstance(backend, FaissBackend)
    assert backend.index_type == "hnsw"


def test_build_backend_tfidf_ignores_backend_type():
    # no provider -> plain TF-IDF regardless of backend_type
    assert isinstance(build_backend("tfidf", backend_type="hybrid"), TfidfBackend)


def test_build_backend_openai_env_token(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    backend = _embedding_half(build_backend("openai"))
    assert backend._embed_fn._api_key == "sk-test"


def test_build_backend_snowflake_env_token(monkeypatch):
    monkeypatch.setenv("SNOWFLAKE_PAT_TOKEN", "pat-secret")
    backend = _embedding_half(build_backend("snowflake", account="org-acct"))
    assert backend._embed_fn._token == "pat-secret"
    assert backend._embed_fn._account == "org-acct"


def test_build_backend_malgra():
    backend = _embedding_half(build_backend("malgra", base_url="http://127.0.0.1:9999"))
    assert backend._embed_fn.base_url == "http://127.0.0.1:9999"


# ------------------------------------------------------------------
# Hardening tests
# ------------------------------------------------------------------


def test_token_flag_removed():
    from zettelkasten_memory.adapters.mcp_server import main

    with pytest.raises(SystemExit):
        import sys
        from unittest.mock import patch

        with patch.object(sys, "argv", ["mcp_server", "--token", "sk-leaky"]):
            main()


def test_encrypt_flag_requires_key(monkeypatch):
    import sys
    from unittest.mock import patch

    from zettelkasten_memory.adapters.mcp_server import main

    for var in ("ZETTEL_MEMORY_KEY", "ZETTEL_MEMORY_KEY_FILE", "ZETTEL_MEMORY_PASSPHRASE"):
        monkeypatch.delenv(var, raising=False)
    with pytest.raises(SystemExit):
        with patch.object(sys, "argv", ["mcp_server", "--encrypt"]):
            main()


def test_corrupt_store_raises_instead_of_clobbering(tmp_path):
    persist = tmp_path / "corrupt.json"
    persist.write_text("{ not valid json !!!")
    with pytest.raises(RuntimeError, match="corrupt or unreadable"):
        create_mcp_server(persist_path=str(persist))
    # the corrupt file was NOT overwritten
    assert persist.read_text() == "{ not valid json !!!"


@pytest.mark.asyncio
async def test_namespace_binding(tmp_path):
    persist = str(tmp_path / "ns.json")
    server_a = create_mcp_server(persist_path=persist, namespace="tenant-a")
    await call_tool(server_a, "memory_store", {"content": "alpha secret plans"})

    server_b = create_mcp_server(persist_path=persist, namespace="tenant-b")
    results = json.loads(
        await call_tool(server_b, "memory_search", {"query": "alpha secret plans"})
    )
    assert results == []
    stats = json.loads(await call_tool(server_b, "memory_stats"))
    # scoped stats: tenant-b sees only its own (empty) namespace, and the
    # response must not disclose tenant-a's existence, count, or the global map
    assert stats["total_zettels"] == 0
    assert "namespaces" not in stats
    assert "tenant-a" not in json.dumps(stats)


@pytest.mark.asyncio
async def test_encrypted_persistence(tmp_path, monkeypatch):
    pytest.importorskip("cryptography")
    import os as _os

    from zettelkasten_memory.crypto import MAGIC

    monkeypatch.setenv("ZETTEL_MEMORY_KEY", _os.urandom(32).hex())
    persist = tmp_path / "enc.bin"
    server = create_mcp_server(persist_path=str(persist), encrypt=True)
    await call_tool(server, "memory_store", {"content": "classified memo"})
    raw = persist.read_bytes()
    assert raw.startswith(MAGIC)
    assert b"classified memo" not in raw


@pytest.mark.asyncio
async def test_oversized_content_returns_error_json(tmp_path, monkeypatch):
    monkeypatch.setenv("ZETTEL_MAX_CONTENT_BYTES", "64")
    server = create_mcp_server(persist_path=str(tmp_path / "m.json"))
    result = json.loads(await call_tool(server, "memory_store", {"content": "x" * 200}))
    assert "error" in result and "limit" in result["error"]


# ------------------------------------------------------------------
# TF-IDF server tests (default backend)
# ------------------------------------------------------------------


@pytest.mark.asyncio
async def test_memory_store_and_get(mcp_server):
    store_result = await call_tool(
        mcp_server,
        "memory_store",
        {
            "content": "The project uses FastAPI and PostgreSQL",
            "tags": ["architecture", "backend"],
            "importance": 0.8,
        },
    )
    data = json.loads(store_result)
    assert "id" in data
    assert "architecture" in data["tags"]

    get_result = await call_tool(mcp_server, "memory_get", {"memory_id": data["id"]})
    memory = json.loads(get_result)
    assert memory["content"] == "The project uses FastAPI and PostgreSQL"
    assert memory["importance"] == 0.8


@pytest.mark.asyncio
async def test_memory_search(mcp_server):
    await call_tool(
        mcp_server, "memory_store", {"content": "FastAPI is used for the REST API layer"}
    )
    await call_tool(mcp_server, "memory_store", {"content": "PostgreSQL is the primary database"})
    await call_tool(
        mcp_server, "memory_store", {"content": "The user prefers dark mode in the IDE"}
    )

    results = json.loads(
        await call_tool(
            mcp_server,
            "memory_search",
            {
                "query": "what database does the project use?",
                "limit": 3,
            },
        )
    )
    assert len(results) > 0
    assert any("PostgreSQL" in r["content"] for r in results)


@pytest.mark.asyncio
async def test_memory_delete(mcp_server):
    r = await call_tool(mcp_server, "memory_store", {"content": "temporary note to delete"})
    memory_id = json.loads(r)["id"]

    assert json.loads(await call_tool(mcp_server, "memory_delete", {"memory_id": memory_id}))[
        "deleted"
    ]
    assert "error" in json.loads(
        await call_tool(mcp_server, "memory_get", {"memory_id": memory_id})
    )
    assert not json.loads(await call_tool(mcp_server, "memory_delete", {"memory_id": memory_id}))[
        "deleted"
    ]


@pytest.mark.asyncio
async def test_memory_connections(mcp_server):
    r1 = await call_tool(
        mcp_server, "memory_store", {"content": "FastAPI handles REST API requests"}
    )
    r2 = await call_tool(mcp_server, "memory_store", {"content": "REST API endpoints use JWT auth"})

    connected = json.loads(
        await call_tool(
            mcp_server,
            "memory_connections",
            {
                "memory_id": json.loads(r1)["id"],
                "depth": 1,
            },
        )
    )
    assert isinstance(connected, list)


@pytest.mark.asyncio
async def test_memory_graph(mcp_server):
    await call_tool(mcp_server, "memory_store", {"content": "first memory about deploys"})
    await call_tool(mcp_server, "memory_store", {"content": "second memory about deploys"})
    g = json.loads(await call_tool(mcp_server, "memory_graph"))
    assert g["total"] == 2 and len(g["nodes"]) == 2
    assert g["truncated"] is False


@pytest.mark.asyncio
async def test_memory_stats(mcp_server):
    assert json.loads(await call_tool(mcp_server, "memory_stats"))["total_zettels"] == 0

    await call_tool(mcp_server, "memory_store", {"content": "first memory"})
    await call_tool(mcp_server, "memory_store", {"content": "second memory"})
    assert json.loads(await call_tool(mcp_server, "memory_stats"))["total_zettels"] == 2


@pytest.mark.asyncio
async def test_memory_reflect(mcp_server):
    await call_tool(mcp_server, "memory_store", {"content": "the app uses FastAPI"})
    await call_tool(mcp_server, "memory_store", {"content": "FastAPI serves the REST API"})
    # TF-IDF fixture: use terms present in the content
    r = json.loads(await call_tool(mcp_server, "memory_reflect", {"topic": "FastAPI REST API"}))
    assert r["found"] >= 1
    assert r["context"]  # provenance-wrapped context string for the agent
    assert "id" in r["memories"][0]


@pytest.mark.asyncio
async def test_memory_prune(mcp_server):
    await call_tool(mcp_server, "memory_store", {"content": "keep me", "importance": 0.9})
    await call_tool(mcp_server, "memory_store", {"content": "prune me", "importance": 0.1})
    # dry run reports without deleting
    dry = json.loads(await call_tool(mcp_server, "memory_prune", {"min_importance": 0.5}))
    assert dry["dry_run"] is True and dry["removed"] == 0 and dry["matched"] == 1
    assert json.loads(await call_tool(mcp_server, "memory_stats"))["total_zettels"] == 2
    # real deletion
    wet = json.loads(
        await call_tool(mcp_server, "memory_prune", {"min_importance": 0.5, "dry_run": False})
    )
    assert wet["removed"] == 1
    assert json.loads(await call_tool(mcp_server, "memory_stats"))["total_zettels"] == 1


@pytest.mark.asyncio
async def test_memory_store_with_metadata(mcp_server):
    r = await call_tool(
        mcp_server,
        "memory_store",
        {
            "content": "deployment uses Docker",
            "metadata": {"source": "team-handbook", "confidence": "high"},
        },
    )
    memory = json.loads(
        await call_tool(mcp_server, "memory_get", {"memory_id": json.loads(r)["id"]})
    )
    assert memory["metadata"]["source"] == "team-handbook"


@pytest.mark.asyncio
async def test_persistence_across_servers(tmp_path):
    persist = str(tmp_path / "persist.json")

    server1 = create_mcp_server(persist_path=persist)
    await call_tool(server1, "memory_store", {"content": "persistent fact"})
    assert json.loads(await call_tool(server1, "memory_stats"))["total_zettels"] == 1

    server2 = create_mcp_server(persist_path=persist)
    assert json.loads(await call_tool(server2, "memory_stats"))["total_zettels"] == 1

    results = json.loads(await call_tool(server2, "memory_search", {"query": "persistent"}))
    assert "persistent fact" in results[0]["content"]


# ------------------------------------------------------------------
# Ollama embedding server tests (real semantic search)
# ------------------------------------------------------------------


@pytest.mark.asyncio
async def test_ollama_server_semantic_search(mcp_server_ollama):
    """MCP server with Ollama returns semantically correct results."""
    await call_tool(
        mcp_server_ollama,
        "memory_store",
        {
            "content": "The application is deployed using Docker containers on AWS ECS",
        },
    )
    await call_tool(
        mcp_server_ollama,
        "memory_store",
        {
            "content": "Authentication uses JSON Web Tokens for session management",
        },
    )
    await call_tool(
        mcp_server_ollama,
        "memory_store",
        {
            "content": "The frontend is built with React and TypeScript",
        },
    )

    results = json.loads(
        await call_tool(
            mcp_server_ollama,
            "memory_search",
            {
                "query": "how do we ship the app to production?",
            },
        )
    )
    assert len(results) > 0
    assert "Docker" in results[0]["content"]


@pytest.mark.asyncio
async def test_ollama_server_store_search_delete_cycle(mcp_server_ollama):
    """Full lifecycle with real embeddings."""
    r = await call_tool(
        mcp_server_ollama,
        "memory_store",
        {
            "content": "PostgreSQL is the primary relational database",
            "tags": ["database"],
            "importance": 0.9,
        },
    )
    memory_id = json.loads(r)["id"]

    results = json.loads(
        await call_tool(
            mcp_server_ollama,
            "memory_search",
            {
                "query": "what database engine do we use?",
            },
        )
    )
    assert any("PostgreSQL" in r["content"] for r in results)

    assert json.loads(
        await call_tool(mcp_server_ollama, "memory_delete", {"memory_id": memory_id})
    )["deleted"]
    assert json.loads(await call_tool(mcp_server_ollama, "memory_stats"))["total_zettels"] == 0


# ------------------------------------------------------------------
# Compressed server tests
# ------------------------------------------------------------------


@pytest.mark.asyncio
async def test_compressed_server_search(mcp_server_compressed):
    """MCP server with compression still returns correct results."""
    await call_tool(
        mcp_server_compressed,
        "memory_store",
        {
            "content": "Machine learning models are trained on GPU clusters",
        },
    )
    await call_tool(
        mcp_server_compressed,
        "memory_store",
        {
            "content": "The CI/CD pipeline runs on GitHub Actions",
        },
    )

    results = json.loads(
        await call_tool(
            mcp_server_compressed,
            "memory_search",
            {
                "query": "how do we train AI models?",
            },
        )
    )
    assert len(results) > 0
    assert "GPU" in results[0]["content"]


def test_embedding_store_served_hybrid_keeps_its_vectors(tmp_path):
    """Upgrading to the hybrid default must not re-embed an embedding store."""
    import numpy as np

    from zettelkasten_memory import ZettelMemory
    from zettelkasten_memory.adapters._tools import build_memory
    from zettelkasten_memory.backends import HybridBackend

    calls: list[str] = []

    def embed(texts):
        calls.extend(texts)
        return np.array([[float(len(t)), 1.0, float(t.count("a"))] for t in texts])

    mem = ZettelMemory(backend=EmbeddingBackend(embed_fn=embed))
    for t in ("alpha note", "beta note", "gamma note"):
        mem.add(t)
    path = str(tmp_path / "s.json")
    mem.save(path)
    calls.clear()
    served = build_memory(path, HybridBackend(embed_fn=embed))
    assert isinstance(served._backend, HybridBackend)
    served.search("alpha", record_access=False)
    assert calls == ["alpha"]  # only the query was embedded


@pytest.mark.parametrize("mode", ["auto", "legacy"])
def test_stdio_server_in_both_mcp_eras(tmp_path, mode):
    """The server as malgra and editors run it (a stdio child process), for a
    2026-07-28 client and for one that uses the initialize handshake."""
    import asyncio
    import os
    import sys

    from mcp import StdioServerParameters
    from mcp.client import Client

    env = {k: v for k, v in os.environ.items() if not k.startswith("ZETTEL_")}
    params = StdioServerParameters(
        command=sys.executable,
        args=["-m", "zettelkasten_memory.adapters.mcp_server", "--persist", str(tmp_path / "m.json")],
        env=env,
    )

    async def go():
        async with Client(params, mode=mode) as client:
            version = client.protocol_version
            names = [t.name for t in (await client.list_tools()).tools]
            await client.call_tool("memory_store", {"content": "kafka retention is seven days"})
            found = await client.call_tool("memory_search", {"query": "kafka retention"})
            return version, names, found

    version, names, found = asyncio.run(go())
    assert (version == "2026-07-28") == (mode == "auto")
    assert {"memory_store", "memory_search", "memory_get"} <= set(names)
    assert "seven days" in found.content[0].text
