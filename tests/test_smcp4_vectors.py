"""SMCP 4.0 test vectors (smcp repo docs/SMCP_PROTOCOL.md §10, tests/smcp4_vectors.json).

Recomputed here from the spec's description with bare primitives, not through
smcp_v4, so the specification and the implementation are checked against each
other; then smcp_v4 is checked to reproduce the vectors."""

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

V = json.loads((Path(__file__).parent / "smcp4_vectors.json").read_text())


def _pub(priv) -> str:
    return (
        priv.public_key()
        .public_bytes(serialization.Encoding.Raw, serialization.PublicFormat.Raw)
        .hex()
    )


def test_vectors_follow_from_the_spec():
    i = V["inputs"]
    server = Ed25519PrivateKey.from_private_bytes(bytes.fromhex(i["server_identity_seed"]))
    client = Ed25519PrivateKey.from_private_bytes(bytes.fromhex(i["client_identity_seed"]))
    c_eph = X25519PrivateKey.from_private_bytes(bytes.fromhex(i["client_eph_private"]))
    s_eph = X25519PrivateKey.from_private_bytes(bytes.fromhex(i["server_eph_private"]))

    assert V["hello"]["eph"] == _pub(c_eph) and V["answer"]["eph"] == _pub(s_eph)
    assert V["answer"]["server_key"] == _pub(server)

    # §10.4 transcript: nine lines
    t = "\n".join(
        [
            "smcp-4",
            i["client_id"],
            i["client_nonce"],
            _pub(c_eph),
            ",".join(i["versions"]),
            i["node_id"],
            i["server_nonce"],
            _pub(s_eph),
            _pub(server),
        ]
    ).encode("ascii")
    assert t.decode() == V["transcript"]
    Ed25519PublicKey.from_public_bytes(bytes.fromhex(_pub(server))).verify(
        bytes.fromhex(V["answer"]["sig"]), b"smcp-4 server\n" + t
    )
    assert V["client_proof"]["client_key"] == _pub(client)
    Ed25519PublicKey.from_public_bytes(bytes.fromhex(_pub(client))).verify(
        bytes.fromhex(V["client_proof"]["client_sig"]), b"smcp-4 client\n" + t
    )

    # §10.5 keys
    shared = c_eph.exchange(X25519PublicKey.from_public_bytes(bytes.fromhex(_pub(s_eph))))
    assert shared == s_eph.exchange(X25519PublicKey.from_public_bytes(bytes.fromhex(_pub(c_eph))))
    salt = hashlib.sha256(t).digest()

    def hkdf(info: str) -> bytes:
        return HKDF(algorithm=hashes.SHA256(), length=32, salt=salt, info=info.encode()).derive(
            shared
        )

    assert hkdf("smcp-4 c2s").hex() == V["key_c2s"] and hkdf("smcp-4 s2c").hex() == V["key_s2c"]
    assert salt.hex()[:32] == V["session_id"]

    # §10.6 messages
    for name, key in (("message_c2s", "key_c2s"), ("message_s2c", "key_s2c")):
        m = V[name]
        env = m["envelope"]
        direction = name.split("_")[1]
        aad = (
            f"smcp-4 {direction}\n{V['session_id']}\n{env['id']}\n{env['type']}\n"
            f"{int(env['timestamp'])}\n{env['seq']}"
        ).encode()
        assert aad.decode() == m["aad"]
        blob = base64.b64decode(env["payload"]["ct"])
        assert blob[:12].hex() == m["gcm_nonce"]
        plain = AESGCM(bytes.fromhex(V[key])).decrypt(blob[:12], blob[12:], aad)
        canonical = json.dumps(
            m["plaintext_payload"], sort_keys=True, separators=(",", ":"), ensure_ascii=False
        ).encode()
        assert plain == canonical
        assert env["encrypted"] is True and env["signature"] is None


def test_smcp_v4_reproduces_the_vectors():
    i = V["inputs"]
    seed = lambda name: bytes.fromhex(i[name])  # noqa: E731
    hs = v4.ClientHandshake(
        i["client_id"],
        identity=v4.identity_from_hex(i["client_identity_seed"]),
        _eph=X25519PrivateKey.from_private_bytes(seed("client_eph_private")),
        _nonce=i["client_nonce"],
    )
    assert hs.hello() == V["hello"]
    answer, server_session = v4.server_answer(
        v4.identity_from_hex(i["server_identity_seed"]),
        i["node_id"],
        V["hello"],
        _eph=X25519PrivateKey.from_private_bytes(seed("server_eph_private")),
        _nonce=i["server_nonce"],
    )
    assert answer == V["answer"]
    session = hs.finish(answer, pinned_server_keys=[V["answer"]["server_key"]])
    assert hs.proof(session) == V["client_proof"]
    m = V["message_c2s"]
    env = session.wrap(
        "auth",
        m["plaintext_payload"],
        msg_id=m["envelope"]["id"],
        ts=m["envelope"]["timestamp"],
        nonce=bytes.fromhex(m["gcm_nonce"]),
    )
    assert env == m["envelope"]
    _, _, opened = server_session.unwrap(env, now=m["envelope"]["timestamp"])
    assert server_session.verify_client(opened)["api_key"] == "example-api-key"
    r = V["message_s2c"]
    _, _, reply = session.unwrap(r["envelope"], now=r["envelope"]["timestamp"])
    assert reply == r["plaintext_payload"]
