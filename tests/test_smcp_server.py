"""Tests for the SMCP v3 server adapter.

Includes a golden wire-compatibility test that re-derives the key schedule and
signature from raw primitives (hashlib/hmac, independent of smcp_protocol) to
guarantee interoperability with existing SMCP v3 clients.
"""

from __future__ import annotations

import asyncio
import base64
import hashlib
import hmac
import json
import time
import uuid

import pytest

pytest.importorskip("cryptography")
pytest.importorskip("jwt")
websockets = pytest.importorskip("websockets")

from zettelkasten_memory.adapters.smcp_protocol import (
    ReplayGuard,
    SMCPCrypto,
    SMCPProtocolError,
    make_message,
    parse_message,
)
from zettelkasten_memory.adapters.smcp_server import SMCPServerConfig, ZettelSMCPServer
from zettelkasten_memory.core import ZettelMemory

SECRET = "test-shared-secret"
API_KEY_A = "api-key-alpha"
API_KEY_B = "api-key-beta"


@pytest.fixture(scope="module")
def crypto() -> SMCPCrypto:
    # PBKDF2 600k is deliberately slow; derive once per module
    return SMCPCrypto(SECRET)


@pytest.fixture()
def server(crypto) -> ZettelSMCPServer:
    config = SMCPServerConfig(
        secret_key=SECRET,
        api_keys={API_KEY_A: "tenant-a", API_KEY_B: "tenant-b"},
        token_ttl=3600,
    )
    srv = ZettelSMCPServer(ZettelMemory(), config)
    srv.crypto = crypto  # reuse module-scoped derivation
    srv._jwt_secret = crypto.derived_jwt_secret
    return srv


def _roundtrip(
    server: ZettelSMCPServer, crypto: SMCPCrypto, msg_type: str, payload: dict, *, encrypt=True
) -> dict:
    """Client-side encode -> server handle -> client-side decode."""
    wire = make_message(crypto, msg_type, payload, encrypt=encrypt)
    response = server._handle_message(parse_message(crypto, json.dumps(wire)))
    return parse_message(crypto, json.dumps(response), max_skew=0)


def _auth(server, crypto, api_key: str) -> str:
    resp = _roundtrip(server, crypto, "auth", {"api_key": api_key})
    assert resp["payload"]["status"] == "success"
    return resp["payload"]["token"]


# ------------------------------------------------------------------
# Golden wire-compat: independent re-derivation from raw primitives
# ------------------------------------------------------------------


def test_wire_compat_key_schedule_and_signature(crypto):
    """Re-derive the v3 key schedule with raw hashlib/HKDF and verify both
    directions of Fernet + HMAC interop with SMCPCrypto."""
    from cryptography.fernet import Fernet
    from cryptography.hazmat.primitives import hashes
    from cryptography.hazmat.primitives.kdf.hkdf import HKDF

    master = hashlib.pbkdf2_hmac("sha256", SECRET.encode(), b"malgra-tunnel-v3", 600_000, dklen=32)
    cipher_key = HKDF(
        algorithm=hashes.SHA256(), length=32, salt=None, info=b"malgra-tunnel-v3-cipher"
    ).derive(master)
    mac_key = HKDF(
        algorithm=hashes.SHA256(), length=32, salt=None, info=b"malgra-tunnel-v3-mac"
    ).derive(master)
    reference_fernet = Fernet(base64.urlsafe_b64encode(cipher_key))

    # payload encrypted by the reference schedule decrypts via SMCPCrypto
    token = reference_fernet.encrypt(json.dumps({"hello": "wire"}).encode()).decode()
    assert crypto.decrypt_payload(token) == {"hello": "wire"}
    # and vice versa
    assert json.loads(reference_fernet.decrypt(crypto.encrypt_payload({"x": 1}).encode())) == {
        "x": 1
    }

    # signature: reference computation (id + type + "<n>.0" + canonical payload)
    mid, mtype, secs = "fixed-id", "tool_invoke", 1750000000
    payload = {"b": 2, "a": 1}
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    expected = hmac.new(
        mac_key, f"{mid}{mtype}{secs}.0{canonical}".encode(), hashlib.sha256
    ).hexdigest()
    assert crypto.sign(mid, mtype, float(secs), payload) == expected


def test_reference_client_envelope_accepted(crypto, server):
    """An envelope built exactly like the canonical client is parsed and served."""
    from cryptography.fernet import Fernet
    from cryptography.hazmat.primitives import hashes
    from cryptography.hazmat.primitives.kdf.hkdf import HKDF

    master = hashlib.pbkdf2_hmac("sha256", SECRET.encode(), b"malgra-tunnel-v3", 600_000, dklen=32)
    fernet = Fernet(
        base64.urlsafe_b64encode(
            HKDF(
                algorithm=hashes.SHA256(), length=32, salt=None, info=b"malgra-tunnel-v3-cipher"
            ).derive(master)
        )
    )
    mac_key = HKDF(
        algorithm=hashes.SHA256(), length=32, salt=None, info=b"malgra-tunnel-v3-mac"
    ).derive(master)

    nonce = uuid.uuid4().hex
    mid, secs = str(uuid.uuid4()), int(time.time())
    payload = {"client_id": "ref", "protocol_version": "3.0", "nonce": nonce}
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    envelope = {
        "id": mid,
        "type": "handshake",
        "timestamp": float(secs),
        "payload": payload,
        "encrypted": False,
        "signature": hmac.new(
            mac_key, f"{mid}handshake{secs}.0{canonical}".encode(), hashlib.sha256
        ).hexdigest(),
    }

    response = server._handle_message(parse_message(crypto, json.dumps(envelope)))
    decoded = json.loads(fernet.decrypt(response["payload"]["encrypted_data"].encode()))
    assert decoded["client_nonce"] == nonce
    assert decoded["protocol_version"] == "3.0"


# ------------------------------------------------------------------
# Protocol layer
# ------------------------------------------------------------------


def test_tampered_signature_rejected(crypto):
    wire = make_message(crypto, "auth", {"api_key": "x"})
    wire["signature"] = "0" * 64
    with pytest.raises(SMCPProtocolError, match="signature"):
        parse_message(crypto, json.dumps(wire))


def test_tampered_payload_rejected(crypto):
    wire = make_message(crypto, "auth", {"api_key": "x"})
    wire["payload"] = {"encrypted_data": wire["payload"]["encrypted_data"][:-4] + "AAAA"}
    with pytest.raises(SMCPProtocolError):
        parse_message(crypto, json.dumps(wire))


def test_stale_message_rejected(crypto):
    wire = make_message(crypto, "heartbeat", {"x": 1})
    wire_old = dict(wire)
    old_ts = float(int(time.time()) - 4000)
    wire_old["timestamp"] = old_ts
    wire_old["signature"] = crypto.sign(wire["id"], "heartbeat", old_ts, wire["payload"])
    with pytest.raises(SMCPProtocolError, match="stale"):
        parse_message(crypto, json.dumps(wire_old), max_skew=300)
    # skew=0 disables the check
    parse_message(crypto, json.dumps(wire_old), max_skew=0)


def test_wrong_secret_cannot_forge(crypto):
    other = SMCPCrypto("completely-different-secret", kdf_salt="other-salt")
    wire = make_message(other, "auth", {"api_key": "x"})
    with pytest.raises(SMCPProtocolError, match="signature"):
        parse_message(crypto, json.dumps(wire))


def test_replay_of_fresh_frame_rejected(crypto):
    """M5: a captured, still-fresh, validly-signed frame cannot be resubmitted."""
    guard = ReplayGuard(ttl=300)
    wire = make_message(crypto, "heartbeat", {"x": 1})
    raw = json.dumps(wire)
    # first delivery is accepted
    parse_message(crypto, raw, max_skew=300, replay_guard=guard)
    # verbatim resubmission is rejected as a replay
    with pytest.raises(SMCPProtocolError, match="replay"):
        parse_message(crypto, raw, max_skew=300, replay_guard=guard)


def test_non_numeric_timestamp_is_protocol_error(crypto):
    """L4: a bad timestamp yields SMCPProtocolError, not a bare ValueError."""
    wire = make_message(crypto, "heartbeat", {"x": 1})
    wire["timestamp"] = "not-a-number"
    # signature no longer matches -> rejected as invalid signature, never crashes
    with pytest.raises(SMCPProtocolError):
        parse_message(crypto, json.dumps(wire), max_skew=300)


# ------------------------------------------------------------------
# Server flow
# ------------------------------------------------------------------


def test_handshake_echoes_nonce(server, crypto):
    nonce = uuid.uuid4().hex
    resp = _roundtrip(
        server,
        crypto,
        "handshake",
        {"client_id": "t", "protocol_version": "3.0", "nonce": nonce},
        encrypt=False,
    )
    assert resp["type"] == "handshake"
    assert resp["payload"]["client_nonce"] == nonce
    assert resp["payload"]["node_id"] == "zettel-memory"


def test_auth_bad_key_rejected(server, crypto):
    resp = _roundtrip(server, crypto, "auth", {"api_key": "wrong"})
    assert resp["type"] == "error"
    assert "Authentication failed" in resp["payload"]["error"]


def test_discovery_requires_token(server, crypto):
    resp = _roundtrip(server, crypto, "capability_discovery", {"token": "garbage"})
    assert resp["type"] == "error"

    token = _auth(server, crypto, API_KEY_A)
    resp = _roundtrip(server, crypto, "capability_discovery", {"token": token})
    caps = resp["payload"]["capabilities"]
    assert set(caps) == {
        "memory_store",
        "memory_search",
        "memory_get",
        "memory_delete",
        "memory_connections",
        "memory_stats",
        "memory_clear",
        "memory_graph",
        "memory_reflect",
        "memory_prune",
        "memory_erase",
        "memory_history",
    }
    assert caps["memory_store"]["auth_required"] is True


def test_tool_invoke_full_cycle(server, crypto):
    token = _auth(server, crypto, API_KEY_A)

    resp = _roundtrip(
        server,
        crypto,
        "tool_invoke",
        {
            "token": token,
            "tool_name": "memory_store",
            "parameters": {"content": "the gateway runs on port 8766", "tags": ["infra"]},
        },
    )
    assert resp["type"] == "tool_response"
    zid = resp["payload"]["result"]["id"]

    resp = _roundtrip(
        server,
        crypto,
        "tool_invoke",
        {
            "token": token,
            "tool_name": "memory_search",
            "parameters": {"query": "gateway port"},
        },
    )
    results = resp["payload"]["result"]
    assert results and results[0]["id"] == zid

    resp = _roundtrip(
        server,
        crypto,
        "tool_invoke",
        {
            "token": token,
            "tool_name": "memory_delete",
            "parameters": {"memory_id": zid},
        },
    )
    assert resp["payload"]["result"]["deleted"] is True


def test_namespace_binding_from_identity(server, crypto):
    token_a = _auth(server, crypto, API_KEY_A)
    token_b = _auth(server, crypto, API_KEY_B)

    _roundtrip(
        server,
        crypto,
        "tool_invoke",
        {
            "token": token_a,
            "tool_name": "memory_store",
            "parameters": {"content": "tenant-a confidential roadmap"},
        },
    )

    resp = _roundtrip(
        server,
        crypto,
        "tool_invoke",
        {
            "token": token_b,
            "tool_name": "memory_search",
            "parameters": {"query": "tenant-a confidential roadmap"},
        },
    )
    assert resp["payload"]["result"] == []

    # client-supplied namespace parameter is ignored
    resp = _roundtrip(
        server,
        crypto,
        "tool_invoke",
        {
            "token": token_b,
            "tool_name": "memory_search",
            "parameters": {"query": "confidential roadmap", "namespace": "tenant-a"},
        },
    )
    assert resp["payload"]["result"] == []


def test_cross_tenant_get_delete_isolated(server, crypto):
    # store as tenant-a, learn the id, then try to read/delete it as tenant-b
    token_a = _auth(server, crypto, API_KEY_A)
    token_b = _auth(server, crypto, API_KEY_B)
    stored = _roundtrip(
        server,
        crypto,
        "tool_invoke",
        {
            "token": token_a,
            "tool_name": "memory_store",
            "parameters": {"content": "tenant-a private id-addressable secret"},
        },
    )
    zid = stored["payload"]["result"]["id"]

    got = _roundtrip(
        server,
        crypto,
        "tool_invoke",
        {"token": token_b, "tool_name": "memory_get", "parameters": {"memory_id": zid}},
    )
    assert got["payload"]["result"] == {"error": "Memory not found"}

    deleted = _roundtrip(
        server,
        crypto,
        "tool_invoke",
        {"token": token_b, "tool_name": "memory_delete", "parameters": {"memory_id": zid}},
    )
    assert deleted["payload"]["result"]["deleted"] is False
    # tenant-a can still read it — tenant-b's delete was a no-op
    still = _roundtrip(
        server,
        crypto,
        "tool_invoke",
        {"token": token_a, "tool_name": "memory_get", "parameters": {"memory_id": zid}},
    )
    assert still["payload"]["result"].get("id") == zid


def test_stats_scoped_to_namespace(server, crypto):
    # H2: a tenant's stats never disclose another tenant's namespace/counts
    token_a = _auth(server, crypto, API_KEY_A)
    token_b = _auth(server, crypto, API_KEY_B)
    _roundtrip(
        server,
        crypto,
        "tool_invoke",
        {
            "token": token_a,
            "tool_name": "memory_store",
            "parameters": {"content": "tenant-a note one"},
        },
    )
    resp = _roundtrip(
        server,
        crypto,
        "tool_invoke",
        {"token": token_b, "tool_name": "memory_stats", "parameters": {}},
    )
    stats = resp["payload"]["result"]
    assert stats["total_zettels"] == 0
    assert "namespaces" not in stats
    assert "tenant-a" not in json.dumps(stats)


def test_graph_is_scoped_and_read_only(server, crypto):
    token_a = _auth(server, crypto, API_KEY_A)
    token_b = _auth(server, crypto, API_KEY_B)

    def call(token, tool, params):
        return _roundtrip(
            server, crypto, "tool_invoke",
            {"token": token, "tool_name": tool, "parameters": params},
        )["payload"]["result"]

    for text in ("the deploy runs from the main branch", "the deploy needs the main branch green",
                 "lunch is at noon"):
        call(token_a, "memory_store", {"content": text, "tags": ["ops"]})
    call(token_a, "memory_search", {"query": "deploy main branch", "limit": 1})

    g = call(token_a, "memory_graph", {})
    assert g["total"] == 3 and g["truncated"] is False
    assert {n["label"] for n in g["nodes"]} >= {"lunch is at noon"}
    assert all(set(n) >= {"id", "label", "tags", "importance", "access_count", "connections"}
               for n in g["nodes"])
    ids = {n["id"] for n in g["nodes"]}
    assert all(a in ids and b in ids for a, b in g["edges"])
    assert g["most_used"] and g["most_used"][0]["access_count"] >= 1

    # looking at the graph is not an access
    again = call(token_a, "memory_graph", {})
    assert [n["access_count"] for n in again["nodes"]] == [n["access_count"] for n in g["nodes"]]

    # capped, and the cap is reported
    small = call(token_a, "memory_graph", {"max_nodes": 1})
    assert len(small["nodes"]) == 1 and small["truncated"] is True

    # another tenant sees nothing of it
    other = call(token_b, "memory_graph", {})
    assert other["total"] == 0 and other["nodes"] == [] and other["edges"] == []
    assert "deploy" not in json.dumps(other)


def test_access_counts_are_saved_without_a_store(crypto, tmp_path):
    """A search changes access metadata; it is saved by flush_reads (the background
    save and the save at shutdown), so it survives a restart with nothing stored since."""
    from zettelkasten_memory.adapters import _tools

    path = str(tmp_path / "store.json")
    config = SMCPServerConfig.from_env(
        {"ZETTEL_SMCP_SECRET_KEY": SECRET, "ZETTEL_SMCP_API_KEY": API_KEY_A}
    )
    srv = ZettelSMCPServer(_tools.build_memory(None), config, persist_path=path, encrypt=False)
    token = _auth(srv, crypto, API_KEY_A)

    def call(tool, params):
        return _roundtrip(
            srv, crypto, "tool_invoke",
            {"token": token, "tool_name": tool, "parameters": params},
        )["payload"]["result"]

    call("memory_store", {"content": "the invoices go out on the first working day"})
    assert srv.flush_reads() is False          # nothing read since the store saved
    call("memory_search", {"query": "invoices first working day", "limit": 1})
    assert srv.flush_reads() is True
    assert srv.flush_reads() is False

    again = ZettelSMCPServer(
        _tools.build_memory(path), config, persist_path=path, encrypt=False
    )
    token2 = _auth(again, crypto, API_KEY_A)
    g = _roundtrip(
        again, crypto, "tool_invoke",
        {"token": token2, "tool_name": "memory_graph", "parameters": {}},
    )["payload"]["result"]
    assert g["nodes"][0]["access_count"] >= 1
    assert g["most_used"]


def test_a_delegate_key_names_the_namespace_and_no_other_key_can(crypto):
    from zettelkasten_memory.adapters import _tools

    config = SMCPServerConfig.from_env({
        "ZETTEL_SMCP_SECRET_KEY": SECRET,
        "ZETTEL_SMCP_API_KEYS": f"{API_KEY_A}=gateway,{API_KEY_B}=tenant-b",
        "ZETTEL_SMCP_DELEGATE_KEYS": API_KEY_A,
        "ZETTEL_SMCP_JWT_SECRET": "an-independent-jwt-secret-of-enough-length",
    })
    srv = ZettelSMCPServer(_tools.build_memory(None), config)
    gateway, plain = _auth(srv, crypto, API_KEY_A), _auth(srv, crypto, API_KEY_B)

    def call(token, tool, params):
        return _roundtrip(
            srv, crypto, "tool_invoke",
            {"token": token, "tool_name": tool, "parameters": params},
        )["payload"]

    call(gateway, "memory_store", {"content": "anna keeps the deploy notes", "namespace": "u-anna"})
    call(gateway, "memory_store", {"content": "ben keeps the invoice notes", "namespace": "u-ben"})
    anna = call(gateway, "memory_graph", {"namespace": "u-anna"})["result"]
    ben = call(gateway, "memory_graph", {"namespace": "u-ben"})["result"]
    assert [n["label"] for n in anna["nodes"]] == ["anna keeps the deploy notes"]
    assert [n["label"] for n in ben["nodes"]] == ["ben keeps the invoice notes"]
    # clearing takes a confirmation and only ever touches the one namespace
    assert call(gateway, "memory_clear", {"namespace": "u-anna"})["result"] == {
        "deleted": 0, "would_delete": 1, "confirm": False}
    assert call(gateway, "memory_clear", {"namespace": "u-anna", "confirm": True})["result"]["deleted"] == 1
    assert call(gateway, "memory_graph", {"namespace": "u-anna"})["result"]["total"] == 0
    assert call(gateway, "memory_graph", {"namespace": "u-ben"})["result"]["total"] == 1
    # without a namespace the delegate works in its own
    assert call(gateway, "memory_stats", {})["result"]["total_zettels"] == 0
    # a path or an empty name is refused, not guessed
    for bad in ("../u-ben", "", "a" * 65, 7):
        assert "bad namespace" in call(gateway, "memory_stats", {"namespace": bad})["error"]
    # an ordinary key naming somebody else's namespace still gets only its own
    mine = call(plain, "memory_graph", {"namespace": "u-anna"})["result"]
    assert mine["total"] == 0 and mine["namespace"] == "tenant-b"
    # a delegate key must be one of the API keys
    with pytest.raises(SystemExit):
        SMCPServerConfig.from_env({"ZETTEL_SMCP_SECRET_KEY": SECRET, "ZETTEL_SMCP_API_KEY": API_KEY_A,
                                   "ZETTEL_SMCP_DELEGATE_KEYS": "some-other-key"})


def test_a_protected_namespace_is_deleted_from_by_an_admin_key_only(crypto):
    """What a team shares: everybody's agent (through the gateway, a delegate) stores and
    reads, nobody's deletes; the admin key (the platform's page) may. Who stored a memory is
    the front end's word only."""
    from zettelkasten_memory.adapters import _tools

    API_KEY_ADMIN = "api-key-admin"
    config = SMCPServerConfig.from_env({
        "ZETTEL_SMCP_SECRET_KEY": SECRET,
        "ZETTEL_SMCP_API_KEYS": f"{API_KEY_A}=shared,{API_KEY_ADMIN}=shared,{API_KEY_B}=tenant-b",
        "ZETTEL_SMCP_DELEGATE_KEYS": API_KEY_A,
        "ZETTEL_SMCP_ADMIN_KEYS": API_KEY_ADMIN,
        "ZETTEL_SMCP_PROTECTED_NAMESPACES": "team",
        "ZETTEL_SMCP_JWT_SECRET": "an-independent-jwt-secret-of-enough-length",
    })
    srv = ZettelSMCPServer(_tools.build_memory(None), config)
    gateway, admin, plain = (_auth(srv, crypto, k) for k in (API_KEY_A, API_KEY_ADMIN, API_KEY_B))

    def call(token, tool, params):
        return _roundtrip(
            srv, crypto, "tool_invoke",
            {"token": token, "tool_name": tool, "parameters": params},
        )["payload"]

    mid = call(gateway, "memory_store", {"content": "the deploy runs from main", "namespace": "team",
                                         "author": "u-anna", "metadata": {"author": "u-forged"}})["result"]["id"]
    call(gateway, "memory_store", {"content": "nobody said who", "namespace": "team"})
    nodes = {n["label"]: n for n in call(gateway, "memory_graph", {"namespace": "team"})["result"]["nodes"]}
    assert nodes["the deploy runs from main"]["author"] == "u-anna"
    assert nodes["nobody said who"]["author"] == ""
    # an ordinary key cannot say who wrote something, not even through the metadata
    call(plain, "memory_store", {"content": "mine", "author": "u-anna", "metadata": {"author": "u-anna"}})
    assert call(plain, "memory_graph", {})["result"]["nodes"][0]["author"] == ""
    # the gateway's agents cannot delete from the team's memory, in any of the four ways
    for tool, params in (("memory_delete", {"memory_id": mid}), ("memory_clear", {"confirm": True}),
                         ("memory_prune", {"dry_run": False, "min_importance": 1.0}),
                         ("memory_erase", {"dry_run": False, "written_by": "u-anna"})):
        err = call(gateway, tool, {**params, "namespace": "team"})["error"]
        assert "only the account's admins" in err
    # a dry-run prune or erase only looks, so it is allowed
    assert "error" not in call(gateway, "memory_prune", {"namespace": "team", "dry_run": True})
    looked = call(gateway, "memory_erase", {"namespace": "team", "written_by": "u-anna"})["result"]
    assert looked["dry_run"] and looked["ids"] == [mid]
    assert call(gateway, "memory_graph", {"namespace": "team"})["result"]["total"] == 2
    # ...but they still delete their own, unprotected memories
    own = call(gateway, "memory_store", {"content": "my note", "namespace": "u-anna"})["result"]["id"]
    assert call(gateway, "memory_delete", {"memory_id": own, "namespace": "u-anna"})["result"]["deleted"] is True
    # the admin key deletes from the team's memory, and from a person's (somebody who left)
    assert call(admin, "memory_delete", {"memory_id": mid, "namespace": "team"})["result"]["deleted"] is True
    call(gateway, "memory_store", {"content": "ben's note", "namespace": "u-ben"})
    assert call(admin, "memory_clear", {"namespace": "u-ben", "confirm": True})["result"]["deleted"] == 1
    assert call(admin, "memory_clear", {"namespace": "team", "confirm": True})["result"]["deleted"] == 1
    # an admin key must be one of the API keys
    with pytest.raises(SystemExit):
        SMCPServerConfig.from_env({"ZETTEL_SMCP_SECRET_KEY": SECRET, "ZETTEL_SMCP_API_KEY": API_KEY_A,
                                   "ZETTEL_SMCP_ADMIN_KEYS": "some-other-key"})


def test_caps_per_namespace_and_no_personal_data_in_a_protected_one(crypto):
    """A person's memory forgets its own least valuable memories beyond its cap and
    nobody else's; the team's refuses when full and takes no personal data."""
    from zettelkasten_memory.adapters import _tools
    from zettelkasten_memory.camouflage import detect

    config = SMCPServerConfig.from_env({
        "ZETTEL_SMCP_SECRET_KEY": SECRET,
        "ZETTEL_SMCP_API_KEY": API_KEY_A,
        "ZETTEL_SMCP_DELEGATE_KEYS": API_KEY_A,
        "ZETTEL_SMCP_PROTECTED_NAMESPACES": "team",
        "ZETTEL_SMCP_NAMESPACE_CAP": "3",
        "ZETTEL_SMCP_PROTECTED_CAP": "2",
    })
    mem = _tools.build_memory(None)
    srv = ZettelSMCPServer(mem, config)
    assert mem.max_zettels >= 10_000_000, "the caps per namespace decide, not the store-wide one"
    gw = _auth(srv, crypto, API_KEY_A)

    def call(tool, params):
        return _roundtrip(srv, crypto, "tool_invoke",
                          {"token": gw, "tool_name": tool, "parameters": params})["payload"]

    # Ben's memory is untouched by Anna's filling hers
    call("memory_store", {"content": "ben's only note", "namespace": "u-ben", "importance": 0.1})
    for i in range(5):
        out = call("memory_store", {"content": f"anna note {i} about topic {i}", "namespace": "u-anna",
                                    "importance": 0.9 if i == 0 else 0.2})["result"]
    assert out.get("forgotten") == 1
    anna = call("memory_graph", {"namespace": "u-anna"})["result"]
    assert anna["total"] == 3 and (anna["cap"], anna["when_full"]) == (3, "forget")
    assert "anna note 0 about topic 0" in [n["label"] for n in anna["nodes"]], "the valuable one stays"
    assert call("memory_stats", {"namespace": "u-ben"})["result"]["total_zettels"] == 1
    # the team's: personal data is refused, in the content, tags or metadata
    for params in ({"content": "write to anna@example.com"}, {"content": "call +31 6 1234 5678"},
                   {"content": "the card", "tags": ["4111 1111 1111 1111"]},
                   {"content": "x", "metadata": {"contact": "ben@example.org"}}):
        err = call("memory_store", {**params, "namespace": "team"})["error"]
        assert "takes no personal data" in err
    # ...while a person's own memory may hold it, and dates and versions are not phone numbers
    assert "error" not in call("memory_store", {"content": "my mail is anna@example.com", "namespace": "u-anna"})
    assert detect("released 2026-11-18, version 1.16.0 on 192.168.1.100") == []
    # full: refused, nothing dropped
    call("memory_store", {"content": "deploys run from main", "namespace": "team"})
    call("memory_store", {"content": "staging resets on monday", "namespace": "team"})
    err = call("memory_store", {"content": "one more fact", "namespace": "team"})["error"]
    assert "full" in err
    team = call("memory_graph", {"namespace": "team"})["result"]
    assert team["total"] == 2 and (team["cap"], team["when_full"]) == (2, "refuse")


def test_document_namespaces_refuse_when_full_and_take_personal_data(crypto):
    """A document namespace (`docs.`) accepts personal data and refuses rather than forgets
    at its own cap; only an admin key may delete from it."""
    from zettelkasten_memory.adapters import _tools

    API_KEY_ADMIN = "api-key-admin"
    config = SMCPServerConfig.from_env({
        "ZETTEL_SMCP_SECRET_KEY": SECRET,
        "ZETTEL_SMCP_API_KEYS": f"{API_KEY_A}=shared,{API_KEY_ADMIN}=shared",
        "ZETTEL_SMCP_DELEGATE_KEYS": API_KEY_A,
        "ZETTEL_SMCP_ADMIN_KEYS": API_KEY_ADMIN,
        "ZETTEL_SMCP_DOCUMENT_NAMESPACES": "docs.",
        "ZETTEL_SMCP_DOCUMENT_CAP": "2",
        "ZETTEL_SMCP_JWT_SECRET": "an-independent-jwt-secret-of-enough-length",
    })
    srv = ZettelSMCPServer(_tools.build_memory(None), config)
    gateway, admin = (_auth(srv, crypto, k) for k in (API_KEY_A, API_KEY_ADMIN))

    def call(token, tool, params):
        return _roundtrip(
            srv, crypto, "tool_invoke",
            {"token": token, "tool_name": tool, "parameters": params},
        )["payload"]

    # personal data is accepted (documents contain it; the gateway masks it downstream)
    out = call(gateway, "memory_store",
               {"content": "client anna@example.com owes €500", "namespace": "docs.a"})["result"]
    assert "error" not in out
    mid = out["id"]
    # a person's ordinary namespace still forgets, so it is NOT a document namespace
    assert call(gateway, "memory_stats", {"namespace": "docs.a"})["result"]["when_full"] == "refuse"
    # fill it: refused, nothing dropped
    call(gateway, "memory_store", {"content": "second chunk", "namespace": "docs.a"})
    err = call(gateway, "memory_store", {"content": "third chunk", "namespace": "docs.a"})["error"]
    assert "full" in err
    stats = call(gateway, "memory_stats", {"namespace": "docs.a"})["result"]
    assert stats["total_zettels"] == 2 and (stats["cap"], stats["when_full"]) == (2, "refuse")
    # the gateway's agents cannot delete from it; the admin key can
    err = call(gateway, "memory_delete", {"memory_id": mid, "namespace": "docs.a"})["error"]
    assert "only the account's admins" in err
    assert call(admin, "memory_delete", {"memory_id": mid, "namespace": "docs.a"})["result"]["deleted"] is True


def test_limit_is_clamped(server, crypto):
    token = _auth(server, crypto, API_KEY_A)
    resp = _roundtrip(
        server,
        crypto,
        "tool_invoke",
        {
            "token": token,
            "tool_name": "memory_search",
            "parameters": {"query": "anything", "limit": 10_000_000},
        },
    )
    # does not raise / hang; returns a bounded (here empty) result
    assert resp["type"] == "tool_response"


def test_expired_jwt_rejected(crypto):
    config = SMCPServerConfig(secret_key=SECRET, api_keys={API_KEY_A: "tenant-a"}, token_ttl=-10)
    server = ZettelSMCPServer(ZettelMemory(), config)
    server.crypto = crypto
    server._jwt_secret = crypto.derived_jwt_secret

    token = _auth(server, crypto, API_KEY_A)
    resp = _roundtrip(
        server,
        crypto,
        "tool_invoke",
        {
            "token": token,
            "tool_name": "memory_stats",
            "parameters": {},
        },
    )
    assert resp["type"] == "error"
    assert "Unauthorized" in resp["payload"]["error"]


def test_oversized_content_returns_tool_error(server, crypto, monkeypatch):
    server.memory.max_content_bytes = 64
    token = _auth(server, crypto, API_KEY_A)
    resp = _roundtrip(
        server,
        crypto,
        "tool_invoke",
        {
            "token": token,
            "tool_name": "memory_store",
            "parameters": {"content": "x" * 200},
        },
    )
    assert resp["type"] == "error"
    assert "limit" in resp["payload"]["error"]


# ------------------------------------------------------------------
# Config from env
# ------------------------------------------------------------------


def test_config_requires_secret_and_api_key():
    with pytest.raises(SystemExit, match="SECRET_KEY"):
        SMCPServerConfig.from_env({})
    with pytest.raises(SystemExit, match="API_KEY"):
        SMCPServerConfig.from_env({"ZETTEL_SMCP_SECRET_KEY": "s"})


def test_config_multi_tenant_and_prefix_fallback():
    cfg = SMCPServerConfig.from_env(
        {
            "SMCP_SECRET_KEY": "s",  # fallback prefix
            "ZETTEL_SMCP_API_KEYS": "k1=ns1, k2=ns2",
            "ZETTEL_SMCP_JWT_SECRET": "independent-secret",  # required for multi-ns
            "ZETTEL_SMCP_PORT": "9999",
        }
    )
    assert cfg.secret_key == "s"
    assert cfg.api_keys == {"k1": "ns1", "k2": "ns2"}
    assert cfg.jwt_secret == "independent-secret"
    assert cfg.port == 9999


def test_config_multi_namespace_needs_no_jwt_secret():
    # the server makes its own token key (independent of the channel secret): no setting
    cfg = SMCPServerConfig.from_env(
        {"ZETTEL_SMCP_SECRET_KEY": "s", "ZETTEL_SMCP_API_KEYS": "k1=ns1,k2=ns2"}
    )
    assert cfg.jwt_secret == ""


def test_token_key_is_shared_by_replicas_and_not_the_channel_secret(tmp_path, crypto):
    """Without ZETTEL_SMCP_JWT_SECRET, processes with the same identity key (or, for a
    version 3 server, the same store) accept each other's tokens; a client holding the
    channel secret still cannot make one."""
    keys = {API_KEY_A: "tenant-a", API_KEY_B: "tenant-b"}

    def server(**cfg):
        config = SMCPServerConfig(secret_key=SECRET, api_keys=keys, **cfg)
        return ZettelSMCPServer(ZettelMemory(), config, str(tmp_path / "memory.bin"))

    ident = str(tmp_path / "server.key")
    one, two = server(identity_key=ident), server(identity_key=ident)
    assert one._jwt_secret == two._jwt_secret
    assert one._jwt_secret != crypto.derived_jwt_secret
    from zettelkasten_memory.adapters import smcp_v4

    raw = smcp_v4.load_or_create_identity(ident).private_bytes_raw().hex()
    assert one._jwt_secret != raw  # derived, not the key itself
    other = ZettelSMCPServer(
        ZettelMemory(),
        SMCPServerConfig(secret_key=SECRET, api_keys=keys, identity_key=str(tmp_path / "b.key")),
    )
    assert other._jwt_secret != one._jwt_secret  # another server, another key

    v3a, v3b = server(), server()  # version 3 only: a key file next to the store
    assert v3a._jwt_secret == v3b._jwt_secret != one._jwt_secret
    assert oct((tmp_path / "memory.bin.tokens").stat().st_mode & 0o777) == "0o600"
    assert server(jwt_secret="explicit-and-long-enough-for-hs256-x")._jwt_secret.startswith(
        "explicit"
    )
    alone = ZettelSMCPServer(ZettelMemory(), SMCPServerConfig(secret_key=SECRET, api_keys=keys))
    assert alone._jwt_secret not in (one._jwt_secret, v3a._jwt_secret)

    # a token from one replica works on the other
    v3a.crypto = v3b.crypto = crypto
    auth = _roundtrip(v3a, crypto, "auth", {"api_key": API_KEY_A})
    token = auth["payload"]["token"]
    resp = _roundtrip(
        v3b, crypto, "tool_invoke", {"token": token, "tool_name": "memory_stats", "parameters": {}}
    )
    assert resp["type"] == "tool_response"


def test_forged_jwt_from_channel_secret_rejected(crypto):
    """C1 regression: a client holding only the channel secret must not be able
    to forge an auth token for any namespace by deriving the old JWT secret."""
    import jwt as pyjwt

    config = SMCPServerConfig(
        secret_key=SECRET,
        api_keys={API_KEY_A: "tenant-a", API_KEY_B: "tenant-b"},
        jwt_secret="server-only-independent-secret",
    )
    server = ZettelSMCPServer(ZettelMemory(), config)
    server.crypto = crypto

    forged = pyjwt.encode(
        {
            "ns": "tenant-a",
            "permissions": ["tool_invoke", "discovery"],
            "exp": int(time.time()) + 3600,
        },
        crypto.derived_jwt_secret,  # what any client could recompute
        algorithm="HS256",
    )
    resp = _roundtrip(
        server,
        crypto,
        "tool_invoke",
        {"token": forged, "tool_name": "memory_stats", "parameters": {}},
    )
    assert resp["type"] == "error"
    assert "Unauthorized" in resp["payload"]["error"]


def test_config_rejects_unsupported_mode():
    with pytest.raises(SystemExit, match="mode"):
        SMCPServerConfig.from_env(
            {
                "ZETTEL_SMCP_SECRET_KEY": "s",
                "ZETTEL_SMCP_API_KEY": "k",
                "SCP_MODE": "enterprise",
            }
        )


# ------------------------------------------------------------------
# End-to-end over a real websocket
# ------------------------------------------------------------------


@pytest.mark.asyncio
async def test_end_to_end_websocket(crypto, tmp_path):
    config = SMCPServerConfig(secret_key=SECRET, api_keys={API_KEY_A: "tenant-a"}, port=0)
    persist = tmp_path / "smcp_memory.json"
    server = ZettelSMCPServer(ZettelMemory(), config, str(persist))
    server.crypto = crypto
    server._jwt_secret = crypto.derived_jwt_secret

    async with websockets.serve(
        server._connection, "127.0.0.1", 0, max_size=config.max_message_bytes
    ) as ws_server:
        port = ws_server.sockets[0].getsockname()[1]

        async with websockets.connect(f"ws://127.0.0.1:{port}") as ws:

            async def rt(msg_type, payload, encrypt=True):
                await ws.send(json.dumps(make_message(crypto, msg_type, payload, encrypt=encrypt)))
                return parse_message(crypto, await ws.recv(), max_skew=0)

            nonce = uuid.uuid4().hex
            hs = await rt("handshake", {"client_id": "e2e", "nonce": nonce}, encrypt=False)
            assert hs["payload"]["client_nonce"] == nonce

            auth = await rt("auth", {"api_key": API_KEY_A})
            token = auth["payload"]["token"]

            caps = await rt("capability_discovery", {"token": token})
            assert "memory_store" in caps["payload"]["capabilities"]

            stored = await rt(
                "tool_invoke",
                {
                    "token": token,
                    "tool_name": "memory_store",
                    "parameters": {"content": "end to end memory over smcp"},
                },
            )
            assert stored["payload"]["status"] == "success"

            found = await rt(
                "tool_invoke",
                {
                    "token": token,
                    "tool_name": "memory_search",
                    "parameters": {"query": "end to end memory"},
                },
            )
            assert found["payload"]["result"]

    assert persist.exists()  # store persisted on write


def test_recorded_by_is_the_authenticated_key_never_the_clients_word(crypto):
    """Who wrote a memory comes from authentication: the key's id, plus the person a
    trusted front end names. A client-supplied recorded_by is ignored."""
    from zettelkasten_memory.adapters import _tools

    config = SMCPServerConfig.from_env({
        "ZETTEL_SMCP_SECRET_KEY": SECRET,
        "ZETTEL_SMCP_API_KEYS": f"{API_KEY_A}=shared,{API_KEY_B}=shared",
        "ZETTEL_SMCP_DELEGATE_KEYS": API_KEY_A,
        "ZETTEL_SMCP_JWT_SECRET": "an-independent-jwt-secret-of-enough-length",
    })
    srv = ZettelSMCPServer(_tools.build_memory(None), config)
    gateway, plain = _auth(srv, crypto, API_KEY_A), _auth(srv, crypto, API_KEY_B)

    def call(token, tool, params):
        return _roundtrip(
            srv, crypto, "tool_invoke", {"token": token, "tool_name": tool, "parameters": params}
        )["payload"]

    kid_b = "key:" + hashlib.sha256(API_KEY_B.encode()).hexdigest()[:12]
    kid_a = "key:" + hashlib.sha256(API_KEY_A.encode()).hexdigest()[:12]
    old = call(plain, "memory_store", {"content": "release train leaves on Tuesdays",
                                       "recorded_by": "the-ceo", "trust": "user",
                                       "source": "standup notes"})["result"]["id"]
    got = call(plain, "memory_get", {"memory_id": old})["result"]
    assert got["recorded_by"] == kid_b and got["trust"] == "user" and got["source"] == "standup notes"

    new = call(gateway, "memory_store", {"content": "release train leaves on Wednesdays",
                                         "supersedes": old, "author": "u-anna"})["result"]
    assert new["supersedes"] == old
    row = call(plain, "memory_search", {"query": "release train"})["result"]
    assert [r["id"] for r in row] == [new["id"]]
    assert row[0]["recorded_by"] == f"u-anna via {kid_a}"
    hist = call(plain, "memory_history", {"memory_id": new["id"]})["result"]
    assert [h["id"] for h in hist] == [old, new["id"]]
    assert hist[0]["status"] == "superseded"
    # a bad time or trust level is a tool error, not a crash
    assert "error" in call(plain, "memory_store", {"content": "x", "trust": "gospel"})
    assert "error" in call(plain, "memory_search", {"query": "x", "as_of": "next tuesday"})
