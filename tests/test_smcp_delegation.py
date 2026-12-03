"""SMCP delegation chains (spec §6): one signed link per hop, each only narrowing what the next
agent may do. Checked against the cross-language vectors in federation_conformance_vectors.json
(the same file SMCP and Malgra verify) and end to end through FederationReceiver."""
import asyncio
import json
import time
from pathlib import Path

import pytest

pytest.importorskip("cryptography")
pytest.importorskip("jwt")
from zettelkasten_memory.adapters import smcp_federation as fed  # noqa: E402

VECTORS = json.loads((Path(__file__).parent / "federation_conformance_vectors.json").read_text())
SECRET = "shared-secret"


# ── conformance: the cross-language delegation vectors ─────────────────────
def test_delegation_vectors():
    d = VECTORS["delegation"]
    assert fed.root_parent_hash(d["client_jwt"]) == d["root_parent"]
    parent, scope = d["root_parent"], None
    for entry in d["chain"]:
        signed, link = entry["signed"], entry["signed"]["link"]
        assert fed._canonical_json(link) == entry["canonical"]
        assert fed.hmac_sign_proof(d["hmac_secret"], entry["canonical"]) == signed["signature"]
        assert fed.link_hash(signed) == entry["link_hash"]
        assert link["parent"] == parent
        if scope is not None:
            assert fed.narrow_scope(scope, link["scope"]) == link["scope"]
        parent, scope = entry["link_hash"], link["scope"]
    assert scope == d["effective_scope"]
    for granted, requested, expected in d["permission_covers"]:
        assert fed.permission_covers(granted, requested) is expected, (granted, requested)


def test_vector_chain_verifies_to_the_narrowed_scope():
    d = VECTORS["delegation"]
    v = fed.ProofValidator("nodeC", d["hmac_secret"])
    claims = {"user": "alice", "permissions": ["task:*"], "exp": 4102444800.0,
              "forwarding_allowed": ["node*"]}
    chain = [e["signed"] for e in d["chain"]]
    ctx = fed.verify_delegation_chain(v, d["client_jwt"], claims, chain, "nodeB", now=1700000100.0)
    assert ctx.scope == d["effective_scope"]
    assert ctx.path == ["nodeA", "nodeB", "nodeC"]
    assert ctx.allows("task:storage") and not ctx.allows("task:ai")
    assert ctx.allows_tool("read_file") and not ctx.allows_tool("search")
    # the wrong sender, the wrong receiver, a token that does not let nodeB forward
    with pytest.raises(ValueError):
        fed.verify_delegation_chain(v, d["client_jwt"], claims, chain, "nodeA", now=1700000100.0)
    with pytest.raises(ValueError):
        fed.verify_delegation_chain(fed.ProofValidator("nodeD", d["hmac_secret"]), d["client_jwt"],
                                    claims, chain, "nodeB", now=1700000100.0)
    with pytest.raises(ValueError):
        fed.verify_delegation_chain(v, d["client_jwt"], {**claims, "forwarding_allowed": ["nodeA"]},
                                    chain, "nodeB", now=1700000100.0)
    # after the second link's lifetime, or under another token
    with pytest.raises(ValueError):
        fed.verify_delegation_chain(v, d["client_jwt"], claims, chain, "nodeB", now=1700003601.0)
    with pytest.raises(ValueError):
        fed.verify_delegation_chain(v, "another.token", claims, chain, "nodeB", now=1700000100.0)
    # a link that was changed after signing
    bad = json.loads(json.dumps(chain))
    bad[1]["link"]["scope"]["tools"] = ["read_file", "write_file"]
    with pytest.raises(ValueError):
        fed.verify_delegation_chain(v, d["client_jwt"], claims, bad, "nodeB", now=1700000100.0)


def test_links_only_narrow():
    now = time.time()
    ctx = fed.root_context("tok", {"user": "u", "permissions": ["task:storage"], "tools": ["read_*"],
                                   "exp": now + 600, "forwarding_allowed": ["*"],
                                   "max_delegation_depth": 1})
    with pytest.raises(PermissionError):
        fed.delegate(ctx, "a", "b", scope={"permissions": ["task:*"]}, hmac_secret=SECRET)
    with pytest.raises(PermissionError):
        fed.delegate(ctx, "a", "b", scope={"permissions": ["task:storage"], "tools": ["write"]},
                     hmac_secret=SECRET)
    with pytest.raises(ValueError):
        fed.delegate(ctx, "a", "b", scope={"permissions": [], "budget": 5}, hmac_secret=SECRET)
    link = fed.delegate(ctx, "a", "b", ttl=60, hmac_secret=SECRET)
    assert link["link"]["scope"] == {"permissions": ["task:storage"], "tools": ["read_*"]}
    assert link["link"]["expires_at"] <= now + 61
    nxt = fed.extend_context(ctx, link)
    with pytest.raises(PermissionError):                       # the hop budget is spent
        fed.delegate(nxt, "b", "c", hmac_secret=SECRET)
    with pytest.raises(PermissionError):                       # only the holder delegates
        fed.delegate(nxt, "x", "c", hmac_secret=SECRET)


# ── end to end through FederationReceiver, with RS256 client tokens ────────
def _issuer():
    from cryptography.hazmat.primitives import serialization
    from cryptography.hazmat.primitives.asymmetric import rsa
    key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    priv = key.private_bytes(serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8,
                             serialization.NoEncryption())
    pub = key.public_key().public_bytes(serialization.Encoding.PEM,
                                        serialization.PublicFormat.SubjectPublicKeyInfo)
    return priv, pub


def _token(priv, **claims):
    import jwt
    now = int(time.time())
    body = {"user": "alice", "permissions": ["task:*"], "forwarding_allowed": ["node*"],
            "iss": fed.FEDERATION_ISSUER, "aud": fed.FEDERATION_AUDIENCE, "iat": now, "exp": now + 600}
    body.update(claims)
    return jwt.encode(body, priv, algorithm="RS256")


def _invoke(receiver):
    async def invoke(tool_name, **params):
        if tool_name == "federated_key_exchange":
            return receiver.key_exchange(params)
        if tool_name == "federated_forward":
            return receiver.forward(params)
        raise AssertionError(tool_name)
    return invoke


def test_three_hops_narrow_and_the_last_node_sees_the_narrowed_scope():
    priv, pub = _issuer()
    tok = _token(priv, tools=["read_*", "search"], origin_node="nodeA")
    seen = {}

    def at_b(task, user, meta):
        seen["b"] = meta
        return {"ran": task["type"], "user": user}

    b = fed.FederationReceiver("nodeB", SECRET, issuer_pem=pub, dispatch=at_b)
    c = fed.FederationReceiver("nodeC", SECRET, issuer_pem=pub, require_delegation_chain=True)
    task = {"type": "storage", "tool": "read_file", "task_id": "t1"}

    async def run():
        r1 = await fed.forward_request(_invoke(b), "nodeA", "nodeB", task, tok, hmac_secret=SECRET,
                                       scope={"permissions": ["task:storage"], "tools": ["read_*"]})
        assert r1 == {"ran": "storage", "user": "alice"}
        assert seen["b"]["delegation"]["path"] == ["nodeA", "nodeB"]
        ctx_b = seen["b"]["delegation_context"]
        r2 = await fed.forward_request(_invoke(c), "nodeB", "nodeC", task, context=ctx_b,
                                       hmac_secret=SECRET,
                                       scope={"permissions": ["task:storage"], "tools": ["read_file"]})
        assert r2["status"] == "success"
        assert r2["forwarding_chain"] == ["nodeA", "nodeB", "nodeC"]
        assert r2["scope"] == {"permissions": ["task:storage"], "tools": ["read_file"]}
        # nodeB cannot hand on more than it holds
        with pytest.raises(PermissionError):
            await fed.forward_request(_invoke(c), "nodeB", "nodeC", task, context=ctx_b,
                                      hmac_secret=SECRET, scope={"permissions": ["task:*"]})
        # a task outside the narrowed scope is refused at the receiver
        with pytest.raises(PermissionError):
            await fed.forward_request(_invoke(c), "nodeB", "nodeC", {"type": "storage", "tool": "write_file"},
                                      context=ctx_b, hmac_secret=SECRET)
        with pytest.raises(PermissionError):
            await fed.forward_request(_invoke(c), "nodeB", "nodeC", {"type": "ai", "tool": "read_file"},
                                      context=ctx_b, hmac_secret=SECRET)

    asyncio.run(run())


def test_an_intermediate_cannot_re_root_or_strip_the_chain():
    priv, pub = _issuer()
    tok = _token(priv, origin_node="nodeA")
    c = fed.FederationReceiver("nodeC", SECRET, issuer_pem=pub)
    task = {"type": "storage", "task_id": "t2"}

    async def run():
        # nodeB holds the token, but only nodeA may start a chain ...
        with pytest.raises(PermissionError):
            await fed.forward_request(_invoke(c), "nodeB", "nodeC", task, tok, hmac_secret=SECRET)
        # ... a chain it signs as the first link anyway is refused ...
        root = fed.root_context(tok, fed.token_claims_unverified(tok))
        forged = fed.delegate(fed.DelegationContext(**{**root.__dict__, "origin": None}),
                              "nodeB", "nodeC", hmac_secret=SECRET)
        signed = fed.build_signed_proof(tok, task, "nodeC", "nodeB", hmac_secret=SECRET,
                                        chain_tip=fed.link_hash(forged))
        with pytest.raises(ValueError, match="origin"):
            await _send(c, "nodeB", {"task": task, "auth_proof": signed, "delegation_chain": [forged]})
        # ... and so is a request with no chain at all from anyone but nodeA
        plain = fed.build_signed_proof(tok, task, "nodeC", "nodeB", hmac_secret=SECRET)
        with pytest.raises(ValueError, match="origin"):
            await _send(c, "nodeB", {"task": task, "auth_proof": plain})

    asyncio.run(run())


async def _send(receiver, node_id, payload):
    """Send a hand-built request (for attacks the sender helpers refuse to make)."""
    ephemeral, my_pub_hex = fed.initiator_ecdh_start()
    ke = receiver.key_exchange({"peer_node": node_id, "peer_pub_hex": my_pub_hex})
    key = fed.initiator_ecdh_finish(ephemeral, ke["peer_pub_hex"], node_id, receiver.node_id)
    enc = fed.encrypt_request(key, fed.session_id_for(node_id, receiver.node_id), payload)
    return receiver.forward({"from_node": node_id, "encrypted_request": enc})


def test_chain_and_proof_must_agree():
    priv, pub = _issuer()
    tok = _token(priv)
    b = fed.FederationReceiver("nodeB", SECRET, issuer_pem=pub)
    task = {"type": "storage", "task_id": "t3"}
    root = fed.root_context(tok, fed.token_claims_unverified(tok))
    wide = fed.delegate(root, "nodeA", "nodeB", hmac_secret=SECRET)
    narrow = fed.delegate(root, "nodeA", "nodeB", scope={"permissions": ["task:storage"]},
                          hmac_secret=SECRET)

    async def run():
        # a proof for the narrow chain does not carry the wide one
        signed = fed.build_signed_proof(tok, task, "nodeB", "nodeA", hmac_secret=SECRET,
                                        chain_tip=fed.link_hash(narrow))
        with pytest.raises(ValueError, match="chain_tip"):
            await _send(b, "nodeA", {"task": task, "auth_proof": signed, "delegation_chain": [wide]})
        # a proof naming a chain, sent without it
        signed = fed.build_signed_proof(tok, task, "nodeB", "nodeA", hmac_secret=SECRET,
                                        chain_tip=fed.link_hash(narrow))
        with pytest.raises(ValueError, match="chain"):
            await _send(b, "nodeA", {"task": task, "auth_proof": signed})

    asyncio.run(run())


def test_require_delegation_chain_refuses_older_peers():
    priv, pub = _issuer()
    tok = _token(priv)
    task = {"type": "storage", "task_id": "t4"}
    plain = fed.build_signed_proof(tok, task, "nodeB", "nodeA", hmac_secret=SECRET)
    strict = fed.FederationReceiver("nodeB", SECRET, issuer_pem=pub, require_delegation_chain=True)
    with pytest.raises(ValueError, match="requires a delegation chain"):
        asyncio.run(_send(strict, "nodeA", {"task": task, "auth_proof": plain}))
    # without the setting, an older peer still gets through, under the token's own scope
    lax = fed.FederationReceiver("nodeB", SECRET, issuer_pem=pub)
    plain = fed.build_signed_proof(tok, task, "nodeB", "nodeA", hmac_secret=SECRET)
    out = asyncio.run(_send(lax, "nodeA", {"task": task, "auth_proof": plain}))
    assert out["scope"] == {"permissions": ["task:*"]}
    assert out["forwarding_chain"] == ["nodeA", "nodeB"]


def test_ps256_links_are_pinned():
    from cryptography.hazmat.primitives import serialization
    from cryptography.hazmat.primitives.asymmetric import rsa
    k = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    priv = k.private_bytes(serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8,
                           serialization.NoEncryption())
    pub = k.public_key().public_bytes(serialization.Encoding.PEM,
                                      serialization.PublicFormat.SubjectPublicKeyInfo)
    claims = {"user": "u", "permissions": ["task:*"], "exp": time.time() + 600, "forwarding_allowed": ["*"]}
    root = fed.root_context("tok", claims)
    v = fed.ProofValidator("nodeB", SECRET)
    v.register_peer_public_key("nodeA", pub)
    good = fed.delegate(root, "nodeA", "nodeB", private_key_pem=priv)
    assert good["sig_alg"] == "PS256"
    assert fed.verify_delegation_chain(v, "tok", claims, [good], "nodeA").path == ["nodeA", "nodeB"]
    hmac_link = fed.delegate(root, "nodeA", "nodeB", hmac_secret=SECRET)   # a downgrade
    with pytest.raises(ValueError, match="PS256"):
        fed.verify_delegation_chain(v, "tok", claims, [hmac_link], "nodeA")
