"""The SMCP 4.0 client, the MCP bridge and /healthz, against a real server
running in a background thread."""

from __future__ import annotations

import asyncio
import contextlib
import json
import threading
import urllib.request

import pytest

pytest.importorskip("cryptography")
pytest.importorskip("jwt")
pytest.importorskip("websockets")

from zettelkasten_memory.adapters import smcp_v4 as v4  # noqa: E402
from zettelkasten_memory.adapters.smcp_client import (  # noqa: E402
    SMCPClient,
    SMCPError,
    connect_sync,
    json_schema,
    main,
)
from zettelkasten_memory.adapters.smcp_server import (  # noqa: E402
    SMCPServerConfig,
    ZettelSMCPServer,
)
from zettelkasten_memory.core import ZettelMemory  # noqa: E402


@contextlib.contextmanager
def running(server: ZettelSMCPServer):
    """Serve on a free loopback port in a thread; yield the port."""
    from websockets.asyncio.server import serve

    loop = asyncio.new_event_loop()
    started = threading.Event()
    holder = {}

    async def start():
        holder["srv"] = await serve(
            server._connection, "127.0.0.1", 0, process_request=server._process_request
        )
        started.set()

    thread = threading.Thread(
        target=lambda: (loop.run_until_complete(start()), loop.run_forever()), daemon=True
    )
    thread.start()
    started.wait(10)
    try:
        yield holder["srv"].sockets[0].getsockname()[1]
    finally:

        async def stop():
            holder["srv"].close()
            await holder["srv"].wait_closed()

        asyncio.run_coroutine_threadsafe(stop(), loop).result(30)
        loop.call_soon_threadsafe(loop.stop)
        thread.join(10)


def _server(tmp_path, **cfg) -> ZettelSMCPServer:
    config = SMCPServerConfig(
        secret_key="",
        v4_only=True,
        api_keys={"key-a": "tenant-a", "key-b": "tenant-b"},
        jwt_secret="j" * 32,
        identity_key=str(tmp_path / "server.key"),
        **cfg,
    )
    return ZettelSMCPServer(ZettelMemory(), config)


def _pin(srv) -> str:
    return v4.public_hex(srv.identity)


def _connect(*args, **kwargs) -> SMCPClient:
    """Connect (handshake + auth), then close; raises what connect raises."""

    async def go():
        client = SMCPClient(*args, **kwargs)
        await client.connect()
        await client.close()
        return client

    return asyncio.run(go())


def test_store_and_search_with_a_pinned_key(tmp_path):
    srv = _server(tmp_path)
    with running(srv) as port:

        async def go():
            async with SMCPClient(
                f"ws://127.0.0.1:{port}", "key-a", server_key=_pin(srv), client_id="agent-1"
            ) as mem:
                await mem.call("memory_store", content="the deploy window is Friday")
                hits = await mem.call("memory_search", query="deploy window")
                tools = await mem.tools()
                return mem.node_id, hits, tools

        node, hits, tools = asyncio.run(go())
    assert node == "zettel-memory"
    assert "Friday" in json.dumps(hits)
    assert "memory_store" in tools and "parameters" in tools["memory_store"]


def test_a_wrong_pin_is_refused(tmp_path):
    srv = _server(tmp_path)
    with running(srv) as port:
        with pytest.raises(SMCPError, match="pinned"):
            _connect(f"ws://127.0.0.1:{port}", "key-a", server_key="ab" * 32)


def test_a_client_must_pin_or_record_the_key():
    with pytest.raises(ValueError, match="pin"):
        SMCPClient("ws://127.0.0.1:1", "key-a")
    with pytest.raises(ValueError, match="ws://"):
        SMCPClient("http://x", "key-a", server_key="ab" * 32)


def test_trust_on_first_use_records_then_enforces(tmp_path, caplog):
    srv = _server(tmp_path)
    known = tmp_path / "known_keys"
    with running(srv) as port:
        url = f"ws://127.0.0.1:{port}"
        with caplog.at_level("WARNING"):
            _connect(url, "key-a", known_keys=known)
        assert "trust on first use" in caplog.text and _pin(srv) in caplog.text
        assert known.read_text().split() == [url, _pin(srv)]
        _connect(url, "key-a", known_keys=known)  # same key: fine
        known.write_text(f"{url} {'cd' * 32}\n")
        with pytest.raises(SMCPError, match="man in the middle"):
            _connect(url, "key-a", known_keys=known)


def test_per_agent_client_keys(tmp_path):
    agent = v4.load_or_create_identity(str(tmp_path / "agent.key"))
    srv = _server(tmp_path, client_keys={"key-a": [v4.public_hex(agent)]})
    with running(srv) as port:
        url = f"ws://127.0.0.1:{port}"
        _connect(url, "key-a", server_key=_pin(srv), identity=tmp_path / "agent.key")
        # the API key without the agent's key is useless
        with pytest.raises(SMCPError, match="registered client key"):
            _connect(url, "key-a", server_key=_pin(srv))
        other = v4.load_or_create_identity(str(tmp_path / "other.key"))
        with pytest.raises(SMCPError, match="registered client key"):
            _connect(url, "key-a", server_key=_pin(srv), identity=other)


def test_tenants_stay_apart(tmp_path):
    srv = _server(tmp_path)
    with running(srv) as port:
        url = f"ws://127.0.0.1:{port}"

        async def go():
            async with SMCPClient(url, "key-a", server_key=_pin(srv)) as a:
                await a.call("memory_store", content="tenant a secret: blue door")
            async with SMCPClient(url, "key-b", server_key=_pin(srv)) as b:
                # a client-supplied namespace is ignored for a non-delegate key
                return await b.call("memory_search", query="blue door", namespace="tenant-a")

        assert "blue door" not in json.dumps(asyncio.run(go()))


def test_token_renewal_and_reconnect(tmp_path):
    srv = _server(tmp_path)
    with running(srv) as port:

        async def go():
            mem = SMCPClient(f"ws://127.0.0.1:{port}", "key-a", server_key=_pin(srv))
            await mem.connect()
            await mem.call("memory_store", content="first")
            mem._token_expires = 0  # expired: renewed before the next request
            await mem.call("memory_stats")
            mem._token, mem._token_expires = "not-a-token", 1e12  # refused: re-auth once
            await mem.call("memory_stats")
            await mem._ws.close()  # a dropped tunnel: re-opened before the next request
            hits = await mem.call("memory_search", query="first")
            await mem.close()
            return hits

        assert "first" in json.dumps(asyncio.run(go()))


def test_server_errors_surface(tmp_path):
    srv = _server(tmp_path)
    with running(srv) as port:

        async def go():
            async with SMCPClient(f"ws://127.0.0.1:{port}", "key-a", server_key=_pin(srv)) as m:
                await m.call("memory_get", zettel_id="nope")

        with pytest.raises(SMCPError):
            asyncio.run(go())
        with pytest.raises(SMCPError, match="Authentication failed"):
            _connect(f"ws://127.0.0.1:{port}", "wrong", server_key=_pin(srv))


def test_sync_client(tmp_path):
    srv = _server(tmp_path)
    with running(srv) as port:
        with connect_sync(f"ws://127.0.0.1:{port}", "key-a", server_key=_pin(srv)) as mem:
            mem.call("memory_store", content="sync works")
            assert "sync works" in json.dumps(mem.call("memory_search", query="sync"))


def test_healthz(tmp_path):
    srv = _server(tmp_path)
    with running(srv) as port:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/healthz", timeout=5) as r:
            assert r.status == 200 and r.headers["Content-Type"] == "application/json"
            body = json.loads(r.read())
    assert body["status"] == "ok" and body["smcp"] == ["4.0"] and body["node_id"] == "zettel-memory"
    assert "version" in body and "memories" not in body


def test_json_schema_from_smcp_parameters():
    s = json_schema(
        {
            "query": {"type": "string", "required": True, "description": "what"},
            "limit": {"type": "integer", "default": 5},
            "trust": {"type": "array", "items": "string"},
            "metadata": {"type": "object"},
        }
    )
    assert s["required"] == ["query"]
    assert s["properties"]["trust"]["items"] == {"type": "string"}
    assert s["properties"]["limit"] == {"type": "integer", "default": 5}
    assert s["properties"]["metadata"]["additionalProperties"] is True


@pytest.mark.parametrize("mode", ["auto", "legacy"])
def test_mcp_bridge_lists_and_forwards(tmp_path, mode):
    """Both MCP eras: 2026-07-28 (what a 2.x client picks by default) and the
    initialize handshake an older client uses."""
    pytest.importorskip("mcp")
    from mcp.client import Client

    from zettelkasten_memory.adapters.smcp_client import build_mcp_bridge

    srv = _server(tmp_path)
    with running(srv) as port:

        async def go():
            client = SMCPClient(f"ws://127.0.0.1:{port}", "key-a", server_key=_pin(srv))
            await client.connect()
            bridge = build_mcp_bridge(client)
            async with Client(bridge, mode=mode) as mcp:
                version = mcp.protocol_version
                tools = await mcp.list_tools()
                await mcp.call_tool("memory_store", {"content": "bridged memory about kafka"})
                found = await mcp.call_tool("memory_search", {"query": "kafka"})
                bad = await mcp.call_tool("memory_get", {"zettel_id": "nope"})
            await client.close()
            return version, tools, found, bad

        version, tools, found, bad = asyncio.run(go())
    assert (version == "2026-07-28") == (mode == "auto")
    names = [t.name for t in tools.tools]
    assert {"memory_store", "memory_search"} <= set(names) and names == sorted(names)
    assert not any(n.startswith("federated_") for n in names)
    search = next(t for t in tools.tools if t.name == "memory_search")
    assert search.input_schema["required"] == ["query"]
    assert "bridged memory" in found.content[0].text
    assert bad.is_error and bad.content[0].text  # the node's refusal, as a tool error


def test_cli_keygen_pubkey_and_call(tmp_path, monkeypatch, capsys):
    key = tmp_path / "k" / "agent.key"
    assert main(["keygen", str(key)]) == 0
    pub = capsys.readouterr().out.strip()
    assert len(pub) == 64 and main(["pubkey", str(key)]) == 0
    assert capsys.readouterr().out.strip() == pub
    with pytest.raises(SystemExit):
        main(["keygen", str(key)])  # never overwrites

    srv = _server(tmp_path)
    with running(srv) as port:
        monkeypatch.setenv("ZETTEL_SMCP_URL", f"ws://127.0.0.1:{port}")
        monkeypatch.setenv("ZETTEL_SMCP_API_KEY", "key-a")
        monkeypatch.setenv("ZETTEL_SMCP_SERVER_KEY", _pin(srv))
        assert main(["call", "memory_store", "content=cli memory", "importance=0.9"]) == 0
        capsys.readouterr()
        assert main(["call", "memory_search", "query=cli"]) == 0
        assert "cli memory" in capsys.readouterr().out
        assert main(["ping"]) == 0
        assert _pin(srv) in capsys.readouterr().out
        monkeypatch.setenv("ZETTEL_SMCP_SERVER_KEY", "ab" * 32)
        assert main(["tools"]) == 1
