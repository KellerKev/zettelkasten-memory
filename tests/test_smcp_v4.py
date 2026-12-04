"""SMCP 4.0 on the memory server (SMCP protocol §10, OAA specs/08 profile version 2), end to end
over a WebSocket, with a client made from the SMCP reference module."""
from __future__ import annotations

import asyncio
import json

import pytest

pytest.importorskip("cryptography")
pytest.importorskip("jwt")
websockets = pytest.importorskip("websockets")

from zettelkasten_memory.adapters import smcp_v4 as v4
from zettelkasten_memory.adapters.smcp_server import SMCPServerConfig, ZettelSMCPServer
from zettelkasten_memory.core import ZettelMemory

SECRET = "a-shared-secret-of-at-least-32-characters"


def _session(server, calls, *, identity=None, pin=None, hello_only=False):
    """Connect, run `calls` [(type, payload)], return the opened answers."""

    async def go():
        async with websockets.serve(server._connection, "127.0.0.1", 0) as srv:
            port = srv.sockets[0].getsockname()[1]
            async with websockets.connect(f"ws://127.0.0.1:{port}") as ws:
                hs = v4.ClientHandshake("gateway", identity=identity)
                await ws.send(json.dumps(v4.plain_envelope("handshake", hs.hello())))
                reply = json.loads(await ws.recv())
                if reply["type"] != "handshake":
                    return [("refused", reply["payload"])]
                sess = hs.finish(reply["payload"], pinned_server_keys=[pin] if pin else None)
                out, token = [], None
                for t, p in calls:
                    p = dict(p)
                    if token and t != "auth":
                        p["token"] = token
                    if sess.send_seq == 0:
                        p.update(hs.proof(sess))
                    await ws.send(json.dumps(sess.wrap(t, p)))
                    r = json.loads(await ws.recv())
                    if not r.get("encrypted"):
                        out.append(("refused", r["payload"]))
                        break
                    _, rt, rp = sess.unwrap(r)
                    token = rp.get("token") or token
                    out.append((rt, rp))
                return out
    return asyncio.run(go())


def _server(tmp_path, **cfg):
    config = SMCPServerConfig(secret_key=cfg.pop("secret_key", SECRET), api_keys={"key-a": "tenant-a"},
                              identity_key=str(tmp_path / "server.key"), **cfg)
    return ZettelSMCPServer(ZettelMemory(), config)


def test_store_and_search_over_version_4(tmp_path):
    srv = _server(tmp_path)
    pin = v4.public_hex(srv.identity)
    out = _session(srv, [("auth", {"api_key": "key-a"}),
                         ("tool_invoke", {"tool_name": "memory_store", "parameters": {"content": "the door is blue"}}),
                         ("tool_invoke", {"tool_name": "memory_search", "parameters": {"query": "door"}})], pin=pin)
    assert [t for t, _ in out] == ["auth", "tool_response", "tool_response"]
    assert "blue" in json.dumps(out[2][1])


def test_an_api_key_bound_to_a_client_key_is_useless_without_it(tmp_path):
    gw = v4.load_or_create_identity(str(tmp_path / "gw.key"))
    nxt = v4.load_or_create_identity(str(tmp_path / "gw-next.key"))
    srv = _server(tmp_path, client_keys={"key-a": [v4.public_hex(gw), v4.public_hex(nxt)]})
    pin = v4.public_hex(srv.identity)
    ok = _session(srv, [("auth", {"api_key": "key-a"})], identity=gw, pin=pin)
    assert ok[0][0] == "auth" and ok[0][1]["status"] == "success"
    # during the gateway's key rotation both keys are accepted
    ok = _session(srv, [("auth", {"api_key": "key-a"})], identity=nxt, pin=pin)
    assert ok[0][1]["status"] == "success"
    other = v4.load_or_create_identity(str(tmp_path / "other.key"))
    no = _session(srv, [("auth", {"api_key": "key-a"})], identity=other, pin=pin)
    assert no[0][0] == "error" and "registered client key" in no[0][1]["error"]
    bare = _session(srv, [("auth", {"api_key": "key-a"})], pin=pin)
    assert bare[0][0] == "error"


def test_v4_only_without_a_shared_secret_refuses_version_3(tmp_path):
    srv = _server(tmp_path, secret_key="", v4_only=True)
    out = _session(srv, [("auth", {"api_key": "key-a"})], pin=v4.public_hex(srv.identity))
    assert out[0][1]["status"] == "success"

    async def v3_hello():
        async with websockets.serve(srv._connection, "127.0.0.1", 0) as s:
            port = s.sockets[0].getsockname()[1]
            async with websockets.connect(f"ws://127.0.0.1:{port}") as ws:
                await ws.send(json.dumps({"id": "x", "type": "handshake", "timestamp": 0.0,
                                          "payload": {"protocol_version": "3.0", "nonce": "n"}, "encrypted": False,
                                          "signature": "00"}))
                return json.loads(await ws.recv())
    r = asyncio.run(v3_hello())
    assert r["type"] == "error" and "requires SMCP 4.0" in r["payload"]["error"]


def test_a_replayed_message_ends_the_session(tmp_path):
    srv = _server(tmp_path)

    async def go():
        async with websockets.serve(srv._connection, "127.0.0.1", 0) as s:
            port = s.sockets[0].getsockname()[1]
            async with websockets.connect(f"ws://127.0.0.1:{port}") as ws:
                hs = v4.ClientHandshake("gateway")
                await ws.send(json.dumps(v4.plain_envelope("handshake", hs.hello())))
                sess = hs.finish(json.loads(await ws.recv())["payload"])
                m = sess.wrap("auth", {"api_key": "key-a"})
                await ws.send(json.dumps(m)); await ws.recv()
                await ws.send(json.dumps(m))
                r = json.loads(await ws.recv())
                try:
                    await asyncio.wait_for(ws.recv(), 2)
                    closed = False
                except websockets.ConnectionClosed:
                    closed = True
                return r, closed
    r, closed = asyncio.run(go())
    assert r["type"] == "error" and "sequence" in r["payload"]["error"] and closed


def test_config_from_env(tmp_path):
    env = {"ZETTEL_SMCP_V4_ONLY": "1", "ZETTEL_SMCP_IDENTITY_KEY": str(tmp_path / "k"),
           "ZETTEL_SMCP_API_KEY": "key-a", "ZETTEL_SMCP_CLIENT_KEYS": "key-a=" + "ab" * 32}
    cfg = SMCPServerConfig.from_env(env)
    assert cfg.v4_only and cfg.client_keys == {"key-a": ["ab" * 32]} and not cfg.secret_key
    two = SMCPServerConfig.from_env(dict(env, ZETTEL_SMCP_CLIENT_KEYS="key-a=" + "ab" * 32 + ",key-a=" + "cd" * 32))
    assert two.client_keys == {"key-a": ["ab" * 32, "cd" * 32]}
    with pytest.raises(SystemExit, match="IDENTITY_KEY"):
        SMCPServerConfig.from_env({"ZETTEL_SMCP_V4_ONLY": "1", "ZETTEL_SMCP_API_KEY": "key-a"})
    with pytest.raises(SystemExit, match="not an API key"):
        SMCPServerConfig.from_env(dict(env, ZETTEL_SMCP_CLIENT_KEYS="nope=" + "ab" * 32))
