"""SMCP 4.0 test vectors, as published in the SMCP repo (docs/SMCP_PROTOCOL.md §10,
tests/smcp_v4_vectors.json; copied here unchanged).

Recomputed from the spec's description with bare primitives, not through
smcp_v4, so the specification and this implementation are checked against each
other; then smcp_v4 is checked to reproduce them."""

from __future__ import annotations

import base64
import hashlib
import json
from pathlib import Path

import pytest

pytest.importorskip("cryptography")

from cryptography.hazmat.primitives import hashes, serialization  # noqa: E402
from cryptography.hazmat.primitives.asymmetric.ed25519 import (  # noqa: E402
    Ed25519PrivateKey,
    Ed25519PublicKey,
)
from cryptography.hazmat.primitives.asymmetric.x25519 import (  # noqa: E402
    X25519PrivateKey,
    X25519PublicKey,
)
from cryptography.hazmat.primitives.ciphers.aead import AESGCM  # noqa: E402
from cryptography.hazmat.primitives.kdf.hkdf import HKDF  # noqa: E402

from zettelkasten_memory.adapters import smcp_v4 as v4  # noqa: E402

V = json.loads((Path(__file__).parent / "smcp_v4_vectors.json").read_text())
K = V["keys"]


def _pub(priv) -> str:
    return (
        priv.public_key()
        .public_bytes(serialization.Encoding.Raw, serialization.PublicFormat.Raw)
        .hex()
    )


def _x(name: str) -> X25519PrivateKey:
    return X25519PrivateKey.from_private_bytes(bytes.fromhex(K[name]))


def test_vectors_follow_from_the_spec():
    server = Ed25519PrivateKey.from_private_bytes(bytes.fromhex(K["server_identity_seed_hex"]))
    client = Ed25519PrivateKey.from_private_bytes(bytes.fromhex(K["client_identity_seed_hex"]))
    c_eph, s_eph = _x("client_ephemeral_private_hex"), _x("server_ephemeral_private_hex")
    hello, answer = V["hello"], V["answer"]
    assert _pub(server) == K["server_key"] == answer["server_key"]
    assert _pub(client) == K["client_key"]
    assert hello["eph"] == _pub(c_eph) and answer["eph"] == _pub(s_eph)

    # §10.2: the transcript, nine lines
    t = "\n".join(
        [
            "smcp-4",
            hello["client_id"],
            hello["nonce"],
            hello["eph"],
            ",".join(hello["versions"]),
            answer["node_id"],
            answer["nonce"],
            answer["eph"],
            answer["server_key"],
        ]
    ).encode("ascii")
    assert t.decode() == V["transcript"]
    assert V["server_signed"].encode() == b"smcp-4 server\n" + t
    assert V["client_signed"].encode() == b"smcp-4 client\n" + t
    Ed25519PublicKey.from_public_bytes(bytes.fromhex(answer["server_key"])).verify(
        bytes.fromhex(answer["sig"]), b"smcp-4 server\n" + t
    )
    Ed25519PublicKey.from_public_bytes(bytes.fromhex(K["client_key"])).verify(
        bytes.fromhex(V["client_proof"]["client_sig"]), b"smcp-4 client\n" + t
    )

    # §10.2: keys
    shared = c_eph.exchange(X25519PublicKey.from_public_bytes(bytes.fromhex(answer["eph"])))
    assert shared == s_eph.exchange(X25519PublicKey.from_public_bytes(bytes.fromhex(hello["eph"])))
    assert shared.hex() == V["shared_secret_hex"]
    salt = hashlib.sha256(t).digest()
    assert salt.hex() == V["salt_hex"] and salt.hex()[:32] == V["session_id"]

    def hkdf(info: str) -> bytes:
        return HKDF(algorithm=hashes.SHA256(), length=32, salt=salt, info=info.encode()).derive(
            shared
        )

    keys = {"c2s": hkdf("smcp-4 c2s"), "s2c": hkdf("smcp-4 s2c")}
    assert keys["c2s"].hex() == V["k_c2s_hex"] and keys["s2c"].hex() == V["k_s2c_hex"]

    # §10.3: messages
    assert V["messages"]
    for m in V["messages"]:
        env = m["envelope"]
        aad = (
            f"smcp-4 {m['direction']}\n{V['session_id']}\n{env['id']}\n{env['type']}\n"
            f"{int(env['timestamp'])}\n{env['seq']}"
        ).encode()
        assert aad.decode() == m["aad"]
        blob = base64.b64decode(env["payload"]["ct"])
        plain = AESGCM(keys[m["direction"]]).decrypt(blob[:12], blob[12:], aad)
        assert plain.decode() == m["plaintext"]
        payload = json.loads(plain)
        assert (
            plain
            == json.dumps(
                payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False
            ).encode()
        )
        assert env["encrypted"] is True and env["signature"] is None


def test_smcp_v4_reproduces_the_vectors():
    hello, answer = V["hello"], V["answer"]
    hs = v4.ClientHandshake(
        hello["client_id"],
        offered=hello["versions"],
        identity=v4.identity_from_hex(K["client_identity_seed_hex"]),
        _eph=_x("client_ephemeral_private_hex"),
        _nonce=hello["nonce"],
    )
    assert hs.hello() == hello
    got, server_session = v4.server_answer(
        v4.identity_from_hex(K["server_identity_seed_hex"]),
        answer["node_id"],
        hello,
        _eph=_x("server_ephemeral_private_hex"),
        _nonce=answer["nonce"],
    )
    assert {k: v for k, v in got.items()} == {k: v for k, v in answer.items() if k != "request_id"}
    session = hs.finish(answer, pinned_server_keys=[K["server_key"]])
    assert session.session_id == V["session_id"]
    assert hs.proof(session) == V["client_proof"]
    for m in V["messages"]:
        env = m["envelope"]
        receiver = server_session if m["direction"] == "c2s" else session
        _, mtype, payload = receiver.unwrap(env, now=env["timestamp"])
        assert mtype == env["type"]
        assert (
            json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
            == m["plaintext"]
        )
