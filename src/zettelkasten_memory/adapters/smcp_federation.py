"""Self-contained SMCP A2A federation port for zettel (receiver side).

This is the Python counterpart to malgra's ``crates/malgra-tunnel/src/federation.rs``
and SMCP's ``smcp_federated_auth.py`` — the interoperable primitives that let a
zettel memory node participate in an SMCP federation as a *receiver* peer (verify
forwarded, token-authorized requests). The module also carries the sender helpers
(``forward_request``/``build_signed_proof``) so the port stays byte-identical to
rixi's, but a memory server only needs the receiver path:

  * forwarding-proof canonicalization + signing/verification (HMAC "HS256" and
    RSA-PSS "PS256", salt=32 per RFC 7518, with algorithm pinning),
  * forward-secret ECDH (P-256) session-key derivation bound to the exchange
    transcript,
  * AES-256-GCM session encryption with the ``session_id`` bound as AAD,
  * RS256 federation client-token verification (issuer/audience pinned).
  * delegation chains (spec §6): one signed link per hop, each only narrowing
    permissions, tools, hop budget and lifetime; the receiver verifies the chain
    and runs the task inside the narrowed scope.

The cross-language contract is ``smcp/tests/federation_conformance_vectors.json``;
``agent/tests/test_smcp_federation.py`` asserts byte-for-byte agreement with it.

Federation verbs travel over the normal SMCP ``tool_invoke`` channel as the tool
names ``federated_key_exchange`` (ECDH setup) and ``federated_forward`` (a
token-authorized cross-node request), exactly as malgra's server dispatches them.
"""
from __future__ import annotations

import hashlib
import hmac
import json
import secrets
import time
import uuid
from dataclasses import dataclass, field
from typing import Any, Awaitable, Callable, Optional

from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import ec, padding
from cryptography.hazmat.primitives.ciphers import Cipher, algorithms, modes
from cryptography.hazmat.primitives.kdf.hkdf import HKDF

# Federation-wide issuer/audience binding. A client token minted by the same
# signer for a *different* service cannot be replayed into the federation.
FEDERATION_ISSUER = "smcp-federation"
FEDERATION_AUDIENCE = "smcp-federation"

_ENC = serialization.Encoding.X962
_FMT = serialization.PublicFormat.UncompressedPoint


# ───────────────────────── proof canonicalization + signing ────────────────
def canonical_proof(proof: dict) -> str:
    """Canonical bytes of a forwarding-proof object: sorted keys, compact
    separators — identical to serde_json's compact output over a sorted map and
    to ``json.dumps(proof, sort_keys=True, separators=(",", ":"))``."""
    return json.dumps(proof, sort_keys=True, separators=(",", ":"))


def hmac_sign_proof(secret: str, canonical: str) -> str:
    return hmac.new(secret.encode(), canonical.encode(), hashlib.sha256).hexdigest()


def hmac_verify_proof(secret: str, canonical: str, signature_hex: str) -> bool:
    try:
        return hmac.compare_digest(hmac_sign_proof(secret, canonical), signature_hex)
    except Exception:
        return False


def _load_private(pem) -> Any:
    return serialization.load_pem_private_key(pem.encode() if isinstance(pem, str) else pem, password=None)


def _load_public(pem) -> Any:
    return serialization.load_pem_public_key(pem.encode() if isinstance(pem, str) else pem)


def sign_ps256_proof(private_key_pem, canonical: str) -> str:
    """Sign a canonical proof with RSA-PSS (PS256, salt length = 32 per RFC 7518),
    hex-encoded. Peers verify with :func:`verify_ps256_proof`."""
    key = _load_private(private_key_pem)
    sig = key.sign(
        canonical.encode(),
        padding.PSS(mgf=padding.MGF1(hashes.SHA256()), salt_length=hashes.SHA256.digest_size),
        hashes.SHA256(),
    )
    return sig.hex()


def verify_ps256_proof(public_key_pem, canonical: str, signature_hex: str) -> bool:
    try:
        pub = _load_public(public_key_pem)
        pub.verify(
            bytes.fromhex(signature_hex),
            canonical.encode(),
            padding.PSS(mgf=padding.MGF1(hashes.SHA256()), salt_length=padding.PSS.MAX_LENGTH),
            hashes.SHA256(),
        )
        return True
    except (InvalidSignature, ValueError):
        return False


# ───────────────────────── forward-secret ECDH (P-256) ─────────────────────
def _pub_bytes(public_key) -> bytes:
    return public_key.public_bytes(encoding=_ENC, format=_FMT)


def derive_ecdh_session(my_private, peer_pub_bytes: bytes, node_id: str, peer_node_id: str) -> bytes:
    """Derive a 32-byte forward-secret session key from a P-256 ECDH exchange:
    HKDF-SHA256 over the shared secret, salt bound to the transcript (SHA-256 of
    the two ephemeral public keys, sorted) and ``info`` = the sorted node pair."""
    peer_pub = ec.EllipticCurvePublicKey.from_encoded_point(ec.SECP256R1(), peer_pub_bytes)
    shared = my_private.exchange(ec.ECDH(), peer_pub)
    my_pub_bytes = _pub_bytes(my_private.public_key())
    transcript = b"".join(sorted([my_pub_bytes, peer_pub_bytes]))
    salt = hashlib.sha256(transcript).digest()
    node_a, node_b = sorted([node_id, peer_node_id])
    info = f"smcp-ecdh-session:{node_a}:{node_b}".encode()
    return HKDF(algorithm=hashes.SHA256(), length=32, salt=salt, info=info).derive(shared)


def perform_ecdh_exchange(peer_pub_hex: str, node_id: str, peer_node_id: str) -> tuple[str, bytes]:
    """Receiver side: given the peer's ephemeral public key (hex, SEC1/X9.62),
    generate our own ephemeral keypair, derive + return ``(our_pub_hex, key)``.
    The ephemeral private key is dropped here (forward secrecy)."""
    ephemeral = ec.generate_private_key(ec.SECP256R1())
    key = derive_ecdh_session(ephemeral, bytes.fromhex(peer_pub_hex), node_id, peer_node_id)
    return _pub_bytes(ephemeral.public_key()).hex(), key


def initiator_ecdh_start() -> tuple[Any, str]:
    """Initiator side, start step: generate an ephemeral keypair, returning
    ``(ephemeral_private, my_pub_hex)``. Send ``my_pub_hex`` to the peer's
    ``federated_key_exchange``; keep the private object for the finish step."""
    ephemeral = ec.generate_private_key(ec.SECP256R1())
    return ephemeral, _pub_bytes(ephemeral.public_key()).hex()


def initiator_ecdh_finish(ephemeral_private, peer_pub_hex: str, node_id: str, peer_node_id: str) -> bytes:
    return derive_ecdh_session(ephemeral_private, bytes.fromhex(peer_pub_hex), node_id, peer_node_id)


def session_id_for(node_id: str, peer_node_id: str) -> str:
    a, b = sorted([node_id, peer_node_id])
    return f"{a}:{b}"


# ───────────────────────── AES-256-GCM session encryption ──────────────────
def encrypt_session(key: bytes, nonce: bytes, plaintext: bytes, session_id: str) -> tuple[str, str]:
    """AES-256-GCM encrypt, binding ``session_id`` as AAD. Returns (ct_hex, tag_hex)."""
    cipher = Cipher(algorithms.AES(key), modes.GCM(nonce))
    enc = cipher.encryptor()
    enc.authenticate_additional_data(session_id.encode())
    ct = enc.update(plaintext) + enc.finalize()
    return ct.hex(), enc.tag.hex()


def decrypt_session(key: bytes, nonce: bytes, ciphertext: bytes, tag: bytes, session_id: str) -> bytes:
    cipher = Cipher(algorithms.AES(key), modes.GCM(nonce, tag))
    dec = cipher.decryptor()
    dec.authenticate_additional_data(session_id.encode())
    return dec.update(ciphertext) + dec.finalize()


def encrypt_request(key: bytes, session_id: str, payload: dict, now: Optional[float] = None) -> dict:
    """Encrypt a forwarded-request payload into the wire ``encrypted_request``
    shape ``{encrypted_data, nonce, tag, session_id, encrypted_at}`` (all hex)."""
    nonce = secrets.token_bytes(12)
    ct_hex, tag_hex = encrypt_session(key, nonce, json.dumps(payload).encode(), session_id)
    return {
        "encrypted_data": ct_hex,
        "nonce": nonce.hex(),
        "tag": tag_hex,
        "session_id": session_id,
        "encrypted_at": time.time() if now is None else now,
    }


# ───────────────────────── RS256 client-token verification ──────────────────
def verify_rs256_token(public_key_pem, token: str, issuer: str = FEDERATION_ISSUER,
                       audience: str = FEDERATION_AUDIENCE) -> dict:
    """Verify an RS256 federation client token against the issuer's PEM public
    key, enforcing issuer/audience + exp/iat. Algorithm-pinned (no HS256
    downgrade). Returns the decoded claims; raises on failure."""
    import jwt

    return jwt.decode(
        token,
        public_key_pem.decode() if isinstance(public_key_pem, bytes) else public_key_pem,
        algorithms=["RS256"],
        audience=audience,
        issuer=issuer,
        options={"require": ["exp", "iat", "aud", "iss"]},
    )


MAX_PROOF_LIFETIME = 900.0      # seconds from now a proof may still be valid (senders use 300)


def task_hashes(task) -> set:
    """The hashes a proof may carry for `task`: SHA-256 over its JSON with sorted keys, in the
    spaced form Python writes and the compact form other implementations write."""
    return {hashlib.sha256(json.dumps(task, sort_keys=True).encode()).hexdigest(),
            hashlib.sha256(json.dumps(task, sort_keys=True,
                                      separators=(",", ":")).encode()).hexdigest()}


# ───────────────────────── delegation chains (SMCP A2A spec §6) ────────────
# A forwarded request carries one signed link per hop; each link can only narrow what the next
# agent may do (permissions, tools, hop budget, lifetime). Byte-compatible with SMCP's
# ``smcp_federated_auth.py`` (conformance vectors under ``delegation``).
DELEGATION_LINK_TYPE = "smcp-delegation"   # domain separation from forwarding proofs
DELEGATION_LINK_VERSION = 1
DEFAULT_DELEGATION_DEPTH = 3     # hop budget when the client token sets no max_delegation_depth
MAX_DELEGATION_DEPTH = 8         # hard ceiling, whatever the token asks for
DELEGATION_CLOCK_SKEW = 60.0     # seconds a link's issued_at may lie in the future
SCOPE_KEYS = frozenset({"permissions", "tools"})


def _canonical_json(obj) -> str:
    """Sorted keys, compact separators — the signing form used across SMCP."""
    return json.dumps(obj, sort_keys=True, separators=(",", ":"))


def root_parent_hash(client_jwt: str) -> str:
    """The ``parent`` of a chain's first link: it binds the chain to one client token."""
    return hashlib.sha256(client_jwt.encode()).hexdigest()


def link_hash(signed_link: dict) -> str:
    """Hash of a signed link (``{link, signature, sig_alg}``): the next link's ``parent`` and a
    proof's ``chain_tip``. Covers the signature, so a link cannot be re-signed under another key
    and keep its place in the chain."""
    return hashlib.sha256(_canonical_json(signed_link).encode()).hexdigest()


def permission_covers(granted: str, requested: str) -> bool:
    """True when ``granted`` includes everything ``requested`` names. A trailing ``*`` is a
    prefix wildcard (``task:*`` covers ``task:storage``); a wildcard is never covered by a
    narrower grant (``task:storage`` does not cover ``task:*``)."""
    if granted == requested:
        return True
    if not granted.endswith("*"):
        return False
    prefix = granted[:-1]
    req = requested[:-1] if requested.endswith("*") else requested
    return req.startswith(prefix)


def _covered_by(requested: list, granted: list) -> list:
    return [r for r in requested if not any(permission_covers(g, r) for g in granted)]


def _validate_scope(scope: Any) -> dict:
    if not isinstance(scope, dict):
        raise ValueError("delegation scope must be an object")
    unknown = set(scope) - SCOPE_KEYS
    if unknown:
        # Fail closed: a dimension this node does not understand cannot be enforced.
        raise ValueError(f"unknown delegation scope keys: {sorted(unknown)}")
    if "permissions" not in scope:
        raise ValueError("delegation scope must list permissions")
    for key in SCOPE_KEYS & set(scope):
        value = scope[key]
        if not isinstance(value, list) or not all(isinstance(v, str) for v in value):
            raise ValueError(f"delegation scope {key!r} must be a list of strings")
    return scope


def narrow_scope(parent: dict, requested: Optional[dict]) -> dict:
    """The scope a link may carry under ``parent``: ``requested`` if it is no wider, ``parent``
    itself when nothing is requested. Raises PermissionError on widening. ``tools`` absent means
    no restriction at that level; once a parent lists tools a child may only list a subset (and
    omitting the key inherits the parent's list)."""
    if requested is None:
        return {k: list(v) for k, v in parent.items()}
    _validate_scope(requested)
    wider = _covered_by(requested["permissions"], parent.get("permissions", []))
    if wider:
        raise PermissionError(f"delegation would widen permissions: {wider}")
    narrowed: dict = {"permissions": list(requested["permissions"])}
    parent_tools = parent.get("tools")
    if "tools" in requested:
        if parent_tools is not None:
            extra = _covered_by(requested["tools"], parent_tools)
            if extra:
                raise PermissionError(f"delegation would widen tools: {extra}")
        narrowed["tools"] = list(requested["tools"])
    elif parent_tools is not None:
        narrowed["tools"] = list(parent_tools)
    return narrowed


def node_allowed(patterns: list, node_id: str) -> bool:
    """``forwarding_allowed`` matching: exact ids or a trailing-``*`` prefix."""
    for pattern in patterns or []:
        if pattern.endswith("*"):
            if node_id.startswith(pattern[:-1]):
                return True
        elif pattern == node_id:
            return True
    return False


@dataclass
class DelegationContext:
    """The security context a node holds for a forwarded request: the client, the effective
    (narrowed) scope, the verified chain that produced it, and what is left of the hop budget and
    lifetime. Pass it to ``forward_request`` to delegate further — it can only get narrower."""
    client_jwt: str
    user: str
    scope: dict
    chain: list
    remaining_depth: int
    expires_at: float
    forwarding_allowed: list = field(default_factory=list)
    # The node the client token was handed to (``origin_node`` claim): only it may start a chain.
    origin: Optional[str] = None

    @property
    def holder(self) -> Optional[str]:
        """The node this context was delegated to (None for a root context)."""
        return self.chain[-1]["link"]["delegatee"] if self.chain else None

    @property
    def path(self) -> list:
        """The verified delegation path, client side first."""
        if not self.chain:
            return []
        return [l["link"]["delegator"] for l in self.chain] + [self.chain[-1]["link"]["delegatee"]]

    def allows(self, permission: str) -> bool:
        return any(permission_covers(g, permission) for g in self.scope.get("permissions", []))

    def allows_tool(self, tool: str) -> bool:
        tools = self.scope.get("tools")
        return tools is None or any(permission_covers(t, tool) for t in tools)

    def summary(self) -> dict:
        """What a tool handler needs to know (no token, no signatures)."""
        return {"user": self.user, "scope": {k: list(v) for k, v in self.scope.items()},
                "path": self.path, "remaining_depth": self.remaining_depth,
                "expires_at": self.expires_at}


def token_claims_unverified(client_jwt: str) -> dict:
    """The claims of a client token WITHOUT checking its signature — only for a sender building
    its own context (the receiver verifies) or a receiver with no issuer key configured."""
    try:
        import jwt
        claims = jwt.decode(client_jwt, options={"verify_signature": False})
        return claims if isinstance(claims, dict) else {}
    except Exception:  # noqa: BLE001 — not a JWT: no claims
        return {}


def _token_depth(claims: dict) -> int:
    depth = claims.get("max_delegation_depth", DEFAULT_DELEGATION_DEPTH)
    if isinstance(depth, bool) or not isinstance(depth, int) or depth < 0:
        raise ValueError("client token max_delegation_depth must be a non-negative integer")
    return min(depth, MAX_DELEGATION_DEPTH)


def root_context(client_jwt: str, claims: dict) -> DelegationContext:
    """The full security context a client token grants, before any delegation."""
    if not isinstance(claims.get("permissions"), list) or "exp" not in claims:
        raise ValueError("client token must carry permissions and exp")
    scope: dict = {"permissions": list(claims["permissions"])}
    if "tools" in claims:
        scope["tools"] = list(claims["tools"])
    _validate_scope(scope)
    return DelegationContext(
        client_jwt=client_jwt, user=claims.get("user", "unknown"), scope=scope, chain=[],
        remaining_depth=_token_depth(claims), expires_at=float(claims["exp"]),
        forwarding_allowed=list(claims.get("forwarding_allowed", [])),
        origin=claims.get("origin_node") or None)


def extend_context(context: DelegationContext, signed_link: dict) -> DelegationContext:
    """The context ``signed_link`` hands to its delegatee."""
    link = signed_link["link"]
    return DelegationContext(
        client_jwt=context.client_jwt, user=context.user, scope=link["scope"],
        chain=context.chain + [signed_link], remaining_depth=link["depth"],
        expires_at=float(link["expires_at"]), forwarding_allowed=context.forwarding_allowed,
        origin=context.origin)


def _sign(canonical: str, hmac_secret: Optional[str], private_key_pem) -> tuple:
    """This node's proof key: PS256 with a private key, else the shared-secret HMAC."""
    if private_key_pem is not None:
        return sign_ps256_proof(private_key_pem, canonical), "PS256"
    if hmac_secret is None:
        raise ValueError("signing needs hmac_secret or private_key_pem")
    return hmac_sign_proof(hmac_secret, canonical), "HS256"


def delegate(context: DelegationContext, node_id: str, target_node: str, *,
             scope: Optional[dict] = None, ttl: Optional[float] = None,
             hmac_secret: Optional[str] = None, private_key_pem=None,
             now: Optional[float] = None) -> dict:
    """Sign one delegation link from ``node_id`` to ``target_node``. ``scope`` must be no wider
    than the context's (None keeps it); ``ttl`` can only shorten the lifetime. The link spends
    one hop of the budget. Raises PermissionError when this node does not hold the context or
    would widen it."""
    holder = context.holder
    if holder is not None and holder != node_id:
        raise PermissionError(f"node {node_id!r} does not hold this context (delegated to {holder!r})")
    if not node_allowed(context.forwarding_allowed, node_id):
        raise PermissionError(f"client token does not allow {node_id!r} to forward")
    if not context.chain and context.origin and context.origin != node_id:
        # Every hop holds the client token; without this, any allowed forwarder could restart
        # from its full scope and undo the narrowing upstream.
        raise PermissionError(
            f"only the token's origin node {context.origin!r} can start a delegation chain")
    if target_node == node_id or target_node in context.path:
        raise PermissionError(f"delegation to {target_node!r} would form a loop")
    if context.remaining_depth < 1:
        raise PermissionError("delegation budget exhausted (max_delegation_depth reached)")
    now = time.time() if now is None else now
    if context.expires_at <= now:
        raise PermissionError("delegation context has expired")
    expires_at = context.expires_at if ttl is None else min(context.expires_at, now + ttl)
    link = {
        "typ": DELEGATION_LINK_TYPE,
        "v": DELEGATION_LINK_VERSION,
        "parent": link_hash(context.chain[-1]) if context.chain else root_parent_hash(context.client_jwt),
        "delegator": node_id,
        "delegatee": target_node,
        "scope": narrow_scope(context.scope, scope),
        "depth": context.remaining_depth - 1,
        "issued_at": now,
        "expires_at": expires_at,
    }
    signature, sig_alg = _sign(_canonical_json(link), hmac_secret, private_key_pem)
    return {"link": link, "signature": signature, "sig_alg": sig_alg}


def verify_delegation_chain(validator: "ProofValidator", client_jwt: str, claims: dict,
                            chain: list, from_node: str,
                            now: Optional[float] = None) -> DelegationContext:
    """Verify a delegation chain presented to ``validator.node_id`` and return the narrowed
    context it grants. Raises ValueError on any break. Checked link by link: the signature (with
    the validator's algorithm pinning), the hash link to the parent (the first link's parent is
    the client token), that the delegator is the previous delegatee and is allowed to forward by
    the token, that scope only narrows, that the hop budget strictly decreases, that the lifetime
    only shortens and has not run out, and that no node appears twice. The last link must be
    from ``from_node`` (the authenticated sender) to this node."""
    now = time.time() if now is None else now
    context = root_context(client_jwt, claims)
    if not isinstance(chain, list) or not chain:
        raise ValueError("delegation chain must be a non-empty list")
    if len(chain) > MAX_DELEGATION_DEPTH:
        raise ValueError("delegation chain is longer than the protocol allows")
    first = chain[0].get("link") if isinstance(chain[0], dict) else None
    if context.origin and (not isinstance(first, dict) or first.get("delegator") != context.origin):
        raise ValueError(f"delegation chain must start at the token's origin node {context.origin!r}")

    seen: set = set()
    for i, signed in enumerate(chain):
        try:
            link = signed["link"]
            signature = signed["signature"]
            sig_alg = signed.get("sig_alg", "HS256")
        except (KeyError, TypeError, AttributeError):
            raise ValueError(f"delegation link {i} is malformed")
        if not isinstance(link, dict):
            raise ValueError(f"delegation link {i} is malformed")
        if link.get("typ") != DELEGATION_LINK_TYPE or link.get("v") != DELEGATION_LINK_VERSION:
            raise ValueError(f"delegation link {i} has an unknown type or version")
        delegator, delegatee = link.get("delegator"), link.get("delegatee")
        if not isinstance(delegator, str) or not isinstance(delegatee, str) or not delegator or not delegatee:
            raise ValueError(f"delegation link {i} must name delegator and delegatee")
        validator.check_signature(_canonical_json(link), signature, sig_alg, delegator,
                                  what=f"delegation link {i}")
        expected_parent = link_hash(chain[i - 1]) if i else root_parent_hash(client_jwt)
        if link.get("parent") != expected_parent:
            raise ValueError(f"delegation link {i} is not chained to its parent")
        if i and delegator != chain[i - 1]["link"]["delegatee"]:
            raise ValueError(f"delegation link {i} is not from the previous delegatee")
        if not node_allowed(context.forwarding_allowed, delegator):
            raise ValueError(f"client token does not allow {delegator!r} to forward")
        if i == 0:
            seen.add(delegator)
        if delegatee in seen:
            raise ValueError(f"delegation chain loops at link {i}")
        seen.add(delegatee)
        depth = link.get("depth")
        if isinstance(depth, bool) or not isinstance(depth, int) or depth < 0 \
                or depth > context.remaining_depth - 1:
            raise ValueError(f"delegation link {i} does not spend the hop budget")
        if not isinstance(link.get("scope"), dict):
            raise ValueError(f"delegation link {i} must carry a scope")
        try:
            scope = narrow_scope(context.scope, link["scope"])
        except (PermissionError, ValueError) as e:
            raise ValueError(f"delegation link {i} scope: {e}")
        if scope != link["scope"]:
            # A link that omits `tools` under a parent that lists them inherits them; the signed
            # scope must say what it grants.
            raise ValueError(f"delegation link {i} scope must state inherited restrictions")
        expires_at, issued_at = link.get("expires_at"), link.get("issued_at")
        if isinstance(expires_at, bool) or isinstance(issued_at, bool) or \
                not isinstance(expires_at, (int, float)) or not isinstance(issued_at, (int, float)):
            raise ValueError(f"delegation link {i} must carry issued_at and expires_at")
        if expires_at > context.expires_at:
            raise ValueError(f"delegation link {i} outlives its parent")
        if expires_at <= now:
            raise ValueError(f"delegation link {i} has expired")
        if issued_at > now + DELEGATION_CLOCK_SKEW:
            raise ValueError(f"delegation link {i} is issued in the future")
        context = extend_context(context, signed)

    last = chain[-1]["link"]
    if last["delegatee"] != validator.node_id:
        raise ValueError(f"delegation chain ends at {last['delegatee']!r}, not this node")
    if last["delegator"] != from_node:
        raise ValueError(f"delegation chain's last delegator {last['delegator']!r} is not the sender {from_node!r}")
    return context


def authorize_task(context: DelegationContext, task: dict) -> None:
    """A forwarded task runs only inside its context: ``task:<type>`` must be a granted
    permission, and a task that names a ``tool`` must be inside the tool restriction."""
    required = f"task:{task.get('type', 'unknown')}"
    if not context.allows(required):
        raise PermissionError(f"delegated context lacks permission: {required}")
    tool = task.get("tool")
    if tool is not None and not context.allows_tool(str(tool)):
        raise PermissionError(f"delegated context does not allow tool: {tool}")


# ───────────────────────── stateful proof validator ────────────────────────
class ProofValidator:
    """Stateful forwarding-proof verifier — the counterpart to SMCP's
    ``verify_forwarding_proof``. Enforces algorithm pinning (a registered-key
    signer MUST be PS256; a strict node rejects HMAC), non-empty ``forwarded_to``
    bound to this node, ``from_node == forwarded_by``, expiry, and single-use
    nonces."""

    def __init__(self, node_id: str, hmac_secret: str, strict_asymmetric: bool = False,
                 seen_nonces: Optional[dict] = None) -> None:
        self.node_id = node_id
        self.hmac_secret = hmac_secret
        self.strict_asymmetric = strict_asymmetric
        self.peer_public_keys: dict[str, Any] = {}   # node_id -> PEM (str/bytes)
        # nonce -> when its proof expires. Pass one dict to every validator of a server, so a
        # proof used on one connection is used up on all of them.
        self._seen_nonces: dict[str, float] = seen_nonces if seen_nonces is not None else {}
        self._max_nonces = 100_000

    def register_peer_public_key(self, node_id: str, pem) -> None:
        self.peer_public_keys[node_id] = pem

    def check_signature(self, canonical: str, signature: str, sig_alg: str, signer: str,
                        what: str = "proof") -> None:
        """A signature by ``signer`` over ``canonical``, with algorithm pinning (a strict node
        accepts only PS256; a signer with a registered key must use PS256). Used for forwarding
        proofs and delegation links alike. Raises ValueError."""
        if self.strict_asymmetric and sig_alg != "PS256":
            raise ValueError(f"this node requires PS256 {what}s" if what == "proof"
                             else f"{what}: this node requires PS256")
        if signer in self.peer_public_keys and sig_alg != "PS256":
            raise ValueError(f"signer {signer!r} has a registered key; PS256 required")
        if sig_alg == "PS256":
            pem = self.peer_public_keys.get(signer)
            if pem is None:
                raise ValueError(f"no registered public key for signer {signer!r}")
            if not isinstance(signature, str) or not verify_ps256_proof(pem, canonical, signature):
                raise ValueError(f"invalid {what} signature")
        elif sig_alg == "HS256":
            if not isinstance(signature, str) or not hmac_verify_proof(self.hmac_secret, canonical, signature):
                raise ValueError(f"invalid {what} signature")
        else:
            raise ValueError(f"unsupported {what} signature algorithm {sig_alg!r}")

    def verify(self, signed: dict, from_node: str, now: Optional[float] = None) -> dict:
        """Verify a signed proof ``{proof, signature, sig_alg}``; return the proof
        dict on success. Consumes the nonce on success (single-use). Raises
        ValueError on any failure."""
        now = time.time() if now is None else now
        proof = signed["proof"]
        signature = signed["signature"]
        sig_alg = signed.get("sig_alg", "HS256")
        signer = proof.get("forwarded_by", "")
        canonical = canonical_proof(proof)

        # Algorithm pinning + signature.
        self.check_signature(canonical, signature, sig_alg, signer)

        # Target binding: non-empty and == self.
        target = proof.get("forwarded_to", "")
        if not target or target != self.node_id:
            raise ValueError(f"proof target {target!r} not this node")
        # Transport sender must match the signature-verified signer.
        if from_node != signer:
            raise ValueError(f"from_node {from_node!r} != forwarded_by {signer!r}")
        # Expiry — and not further off than a proof has reason to be: the signer picks it, and
        # the nonce has to be remembered until then.
        expires_at = float(proof.get("expires_at", 0))
        if expires_at < now:
            raise ValueError("proof expired")
        if expires_at - now > MAX_PROOF_LIFETIME:
            raise ValueError("proof expires too far in the future")
        # Replay: single-use nonce, remembered until its proof has expired (never forgotten
        # while the proof could still be used).
        nonce = proof.get("nonce", "")
        claim = getattr(self._seen_nonces, "claim", None)
        if claim is not None:  # shared with other processes: check and record in one step
            if not nonce or not claim(nonce, expires_at, now):
                raise ValueError("nonce replay or missing")
            return proof
        if not nonce or nonce in self._seen_nonces:
            raise ValueError("nonce replay or missing")
        if len(self._seen_nonces) >= self._max_nonces:
            for old in [n for n, until in self._seen_nonces.items() if until < now]:
                del self._seen_nonces[old]
            if len(self._seen_nonces) >= self._max_nonces:
                raise ValueError("too many proofs in flight")
        self._seen_nonces[nonce] = expires_at
        return proof


class SharedNonces:
    """Used forwarding-proof nonces, shared by every server process that serves one store
    (a file next to it, under its lock): a proof used on one replica is used up on all.
    Nonces are random and say nothing; each is kept until its proof expires."""

    def __init__(self, path: str, max_nonces: int = 100_000) -> None:
        self.path = path
        self.max_nonces = max_nonces

    def claim(self, nonce: str, until: float, now: float) -> bool:
        """Record ``nonce``; False if it was used already (or too many are in flight)."""
        import os

        from zettelkasten_memory.storelock import atomic_write, store_lock

        if any(c.isspace() for c in nonce):
            return False
        with store_lock(self.path):
            live: dict[str, float] = {}
            try:
                with open(self.path, encoding="utf-8") as fh:
                    for line in fh:
                        parts = line.split()
                        if len(parts) == 2:
                            try:
                                live[parts[0]] = float(parts[1])
                            except ValueError:
                                continue
            except FileNotFoundError:
                pass
            if nonce in live:
                return False
            expired = [n for n, t in live.items() if t < now]
            if len(live) >= self.max_nonces or len(expired) > 1_000:
                for n in expired:
                    del live[n]
                if len(live) >= self.max_nonces:
                    return False
                live[nonce] = until
                atomic_write(self.path, "".join(f"{n} {t}\n" for n, t in live.items()).encode())
                return True
            fd = os.open(self.path, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)
            try:
                os.write(fd, f"{nonce} {until}\n".encode())
            finally:
                os.close(fd)
            return True


# ───────────────────────── results back to the sender (A2A spec §9) ─────────
# A forwarded request may carry a reply ticket (bound to the proof by reply_tip); the worker
# answers with numbered result messages signed by its proof key, which the sender fetches with
# federated_result_poll. A result carries no authority and runs nothing.
REPLY_TYPE = "smcp-reply"
RESULT_TYPE = "smcp-result"
RESULT_VERSION = 1
MAX_REPLY_LIFETIME = 30 * 86400.0
RESULT_CLOCK_SKEW = 60.0
MAX_RESULT_WAIT = 25.0
MAX_RESULTS_KEPT = 100
MAX_RESULT_BYTES = 65536
RESULT_STATUSES = frozenset({"accepted", "running", "done", "failed", "rejected", "cancelled",
                             "expired"})
FINAL_STATUSES = frozenset({"done", "failed", "rejected", "cancelled", "expired"})


def reply_tip(reply: dict) -> str:
    """SHA-256 of a reply ticket's canonical JSON: what the forwarding proof carries."""
    return hashlib.sha256(_canonical_json(reply).encode()).hexdigest()


def new_reply(to_node: str, *, accept_until: Optional[float] = None, modes=("pull",),
              ticket: Optional[str] = None) -> dict:
    now = time.time()
    accept_until = float(accept_until if accept_until is not None else now + 86400.0)
    if accept_until <= now or accept_until - now > MAX_REPLY_LIFETIME:
        raise ValueError("accept_until must be in the future and at most 30 days ahead")
    modes = sorted(set(modes) | {"pull"})
    if set(modes) - {"pull", "push"}:
        raise ValueError("modes are pull and push")
    return {"typ": REPLY_TYPE, "v": RESULT_VERSION, "ticket": ticket or secrets.token_hex(32),
            "to": to_node, "accept_until": accept_until, "modes": modes}


def check_reply(reply, from_node: str, now: Optional[float] = None) -> dict:
    """What a worker checks of a reply ticket (its reply_tip already matched). ValueError."""
    now = time.time() if now is None else now
    if not isinstance(reply, dict) or reply.get("typ") != REPLY_TYPE or reply.get("v") != RESULT_VERSION:
        raise ValueError("reply has an unknown type or version")
    if set(reply) - {"typ", "v", "ticket", "to", "accept_until", "modes"}:
        raise ValueError("reply has unknown fields")
    ticket = reply.get("ticket")
    if not isinstance(ticket, str) or len(ticket) != 64 or any(c not in "0123456789abcdef" for c in ticket):
        raise ValueError("reply ticket must be 32 bytes of lowercase hex")
    if reply.get("to") != from_node:
        raise ValueError("reply is addressed to another node than the sender")
    until = reply.get("accept_until")
    if not isinstance(until, (int, float)) or until <= now or \
            until - now > MAX_REPLY_LIFETIME + RESULT_CLOCK_SKEW:
        raise ValueError("reply accept_until is past or too far ahead")
    modes = reply.get("modes")
    if not isinstance(modes, list) or "pull" not in modes or set(modes) - {"pull", "push"}:
        raise ValueError("reply modes must include pull, and only pull and push")
    return reply


def result_message(ticket: str, task_hash: str, from_node: str, to_node: str, seq: int,
                   status: str, *, result=None, note: Optional[str] = None,
                   final: Optional[bool] = None, issued_at: Optional[float] = None) -> dict:
    """An unsigned result message (§9.2)."""
    if status not in RESULT_STATUSES:
        raise ValueError(f"status is one of {sorted(RESULT_STATUSES)}")
    msg = {"typ": RESULT_TYPE, "v": RESULT_VERSION, "ticket": ticket, "task_hash": task_hash,
           "from": from_node, "to": to_node, "seq": int(seq), "status": status,
           "final": bool(status in FINAL_STATUSES if final is None else final),
           "result": result, "note": note,
           "issued_at": float(time.time() if issued_at is None else issued_at)}
    if len(_canonical_json(msg)) > MAX_RESULT_BYTES:
        raise ValueError(f"a result message is at most {MAX_RESULT_BYTES} bytes")
    return msg


def sign_result(msg: dict, *, hmac_secret: Optional[str] = None, private_key_pem=None) -> dict:
    signature, sig_alg = _sign(_canonical_json(msg), hmac_secret, private_key_pem)
    return {"result": msg, "signature": signature, "sig_alg": sig_alg}


class ResultInbox:
    """Sender side of §9: tickets this node issued, and the results it accepted (§9.3), polled
    (:func:`poll_results`) or pushed to it (``federated_result``). A ticket is forgotten once
    its ``accept_until`` has passed; at most ``max_open`` tickets per worker are open at once."""

    def __init__(self, node_id: str, validator: "ProofValidator", *, max_open: int = 1_000) -> None:
        self.node_id = node_id
        self.validator = validator
        self.max_open = max_open
        self.tickets: dict[str, dict] = {}

    def issue(self, worker: str, task_hash: str, reply: dict, now: Optional[float] = None) -> None:
        now = time.time() if now is None else now
        for ticket in [t for t, r in self.tickets.items()
                       if r["accept_until"] + RESULT_CLOCK_SKEW < now]:
            del self.tickets[ticket]
        if sum(1 for r in self.tickets.values() if r["worker"] == worker and not r["final"]) \
                >= self.max_open:
            raise ValueError(f"{self.max_open} reply tickets to {worker} are open already")
        self.tickets[reply["ticket"]] = {"worker": worker, "task_hash": task_hash,
                                         "accept_until": float(reply["accept_until"]),
                                         "modes": list(reply.get("modes") or ["pull"]),
                                         "last": 0, "final": False, "results": []}

    def forget(self, ticket: str) -> None:
        self.tickets.pop(ticket, None)

    def after(self, ticket: str) -> int:
        record = self.tickets.get(ticket)
        return record["last"] if record else 0

    def accept(self, signed_results: list, from_node: Optional[str] = None,
               now: Optional[float] = None) -> list:
        now = time.time() if now is None else now
        accepted = []
        for signed in signed_results:
            msg = self.check(signed, from_node, now)
            if msg is None:
                continue
            record = self.tickets[msg["ticket"]]
            record["last"], record["final"] = msg["seq"], bool(msg["final"])
            record["results"].append(msg)
            accepted.append(msg)
        return accepted

    def accept_push(self, signed_results: list, from_node: str,
                    now: Optional[float] = None) -> Optional[int]:
        """Results a worker pushed (``federated_result``, §9.4), all for one ticket: accepts them
        in order up to the first that fails its checks, and answers the highest seq accepted so
        far (None: none yet), which acknowledges up to it. Raises only when the push brought
        nothing new and something in it failed, so a worker resends from the answer."""
        tickets = {s.get("result", {}).get("ticket") if isinstance(s, dict) and
                   isinstance(s.get("result"), dict) else None for s in signed_results}
        if len(tickets) != 1 or None in tickets:
            raise ValueError("a push carries results for one ticket")
        ticket = tickets.pop()
        before, error = self.after(ticket), None
        for signed in signed_results:
            try:
                self.accept([signed], from_node, now)
            except ValueError as exc:
                error = exc
                break
        last = self.after(ticket)
        if error is not None and last == before:
            raise error
        return last or None

    def check(self, signed, from_node: Optional[str], now: float):
        if not isinstance(signed, dict) or not isinstance(signed.get("result"), dict):
            raise ValueError("a result is {result, signature, sig_alg}")
        msg = signed["result"]
        if msg.get("typ") != RESULT_TYPE or msg.get("v") != RESULT_VERSION:
            raise ValueError("result has an unknown type or version")
        record = self.tickets.get(msg.get("ticket"))
        if record is None:
            raise ValueError("result for a ticket this node did not issue (or has forgotten)")
        if msg.get("to") != self.node_id:
            raise ValueError("result is addressed to another node")
        if msg.get("from") != record["worker"] or (from_node is not None and from_node != record["worker"]):
            raise ValueError("result is not from the node the task was forwarded to")
        if msg.get("task_hash") != record["task_hash"]:
            raise ValueError("result is for another task")
        issued = msg.get("issued_at")
        if not isinstance(issued, (int, float)) or issued > record["accept_until"]:
            raise ValueError("result issued after the ticket's accept_until")
        if issued > now + RESULT_CLOCK_SKEW:
            raise ValueError("result is issued in the future")
        self.validator.check_signature(_canonical_json(msg), signed.get("signature"),
                                       signed.get("sig_alg", "HS256"), msg["from"], what="result")
        seq = msg.get("seq")
        if not isinstance(seq, int) or seq < 1:
            raise ValueError("result seq must be a positive integer")
        if seq <= record["last"]:
            return None
        if record["final"]:
            raise ValueError("result after the final one")
        if seq != record["last"] + 1:
            raise ValueError(f"result {seq} where {record['last'] + 1} belongs (ask again from there)")
        return msg


def open_session_payload(key: bytes, enc: dict, session_id: str) -> dict:
    """Decrypt an ``{encrypted_data, nonce, tag, session_id}`` object of a §7 session."""
    if enc.get("session_id", session_id) != session_id:
        raise ValueError("session_id mismatch")
    nonce = bytes.fromhex(enc.get("nonce", ""))
    if len(nonce) != 12:
        raise ValueError("nonce must be 12 bytes")
    return json.loads(decrypt_session(key, nonce, bytes.fromhex(enc.get("encrypted_data", "")),
                                      bytes.fromhex(enc.get("tag", "")), session_id))


async def push_results(invoke, node_id: str, target_node: str, signed_results: list) -> Optional[int]:
    """Worker side of ``federated_result`` (§9.4) over ``invoke(tool_name, **params)`` connected
    to the node that sent the task: a fresh key exchange, then the encrypted push. Returns the
    highest seq the sender accepted, which acknowledges up to it (None: nothing accepted)."""
    ephemeral, my_pub_hex = initiator_ecdh_start()
    ke = await invoke("federated_key_exchange", peer_node=node_id, peer_pub_hex=my_pub_hex)
    key = initiator_ecdh_finish(ephemeral, ke["peer_pub_hex"], node_id, target_node)
    sid = session_id_for(node_id, target_node)
    enc = encrypt_request(key, sid, {"results": list(signed_results)})
    answer = await invoke("federated_result", from_node=node_id, encrypted_request=enc)
    accepted = open_session_payload(key, answer, sid).get("accepted")
    return accepted if isinstance(accepted, int) and not isinstance(accepted, bool) else None


async def poll_results(invoke, node_id: str, target_node: str, ticket: str, *, after: int = 0,
                       wait: float = 0.0) -> list:
    """Sender side of ``federated_result_poll`` over ``invoke(tool_name, **params)``: a fresh
    key exchange, then the encrypted poll. Returns the signed results, unchecked: hand them
    to :meth:`ResultInbox.accept`."""
    ephemeral, my_pub_hex = initiator_ecdh_start()
    ke = await invoke("federated_key_exchange", peer_node=node_id, peer_pub_hex=my_pub_hex)
    key = initiator_ecdh_finish(ephemeral, ke["peer_pub_hex"], node_id, target_node)
    sid = session_id_for(node_id, target_node)
    enc = encrypt_request(key, sid, {"ticket": ticket, "after": int(after), "wait": float(wait)})
    answer = await invoke("federated_result_poll", from_node=node_id, encrypted_request=enc)
    return list(open_session_payload(key, answer, sid).get("results") or [])


# ───────────────────────── receiver (server side) ──────────────────────────
class FederationReceiver:
    """Receiver-side federation state for one SMCP connection: holds the ECDH
    session keys established via ``federated_key_exchange`` and the proof
    validator. Mirrors malgra's per-connection ``FedRuntime``/``ConnState``.

    ``key_exchange`` and ``forward`` take the ``parameters`` dict of a
    ``tool_invoke`` for the respective verb and return the tool ``result``.
    """

    def __init__(self, node_id: str, hmac_secret: str, *, issuer_pem=None,
                 strict_asymmetric: bool = False,
                 dispatch: Optional[Callable[[dict, Optional[str], dict], Any]] = None,
                 seen_nonces: Optional[dict] = None,
                 require_delegation_chain: bool = False) -> None:
        self.node_id = node_id
        self.issuer_pem = issuer_pem
        # Refuse forwarded requests without a delegation chain (spec §6). Off by default, so an
        # older peer that forwards without one still interoperates under the token's own scope.
        self.require_delegation_chain = require_delegation_chain
        self.validator = ProofValidator(node_id, hmac_secret, strict_asymmetric,
                                        seen_nonces=seen_nonces)
        self.sessions: dict[str, bytes] = {}   # from_node -> session key
        # Optional hook to run the forwarded task against this node's real tools.
        # dispatch(task, client_user, forwarding_metadata) -> result (sync). When
        # None, a malgra-style acknowledgement is returned (matches malgra's
        # server, which verifies and acks without running the inner task).
        self._dispatch = dispatch

    def register_peer_public_key(self, node_id: str, pem) -> None:
        self.validator.register_peer_public_key(node_id, pem)

    def key_exchange(self, params: dict) -> dict:
        peer_node = params.get("peer_node")
        peer_pub_hex = params.get("peer_pub_hex")
        if not peer_node or not peer_pub_hex:
            raise ValueError("federated_key_exchange requires peer_node and peer_pub_hex")
        my_pub_hex, key = perform_ecdh_exchange(peer_pub_hex, self.node_id, peer_node)
        self.sessions[peer_node] = key
        return {"peer_pub_hex": my_pub_hex}

    def open_poll(self, params: dict) -> tuple:
        """A ``federated_result_poll`` request: (from_node, ticket, after, wait)."""
        from_node = params.get("from_node")
        enc = params.get("encrypted_request")
        if not from_node or not isinstance(enc, dict):
            raise ValueError("federated_result_poll requires from_node and encrypted_request")
        key = self.sessions.get(from_node)
        if key is None:
            raise ValueError("no ECDH session for sender (federated_key_exchange required first)")
        req = open_session_payload(key, enc, session_id_for(self.node_id, from_node))
        ticket = req.get("ticket")
        if not isinstance(ticket, str):
            raise ValueError("ticket is required")
        try:
            after = max(0, int(req.get("after") or 0))
            wait = min(max(float(req.get("wait") or 0), 0.0), MAX_RESULT_WAIT)
        except (TypeError, ValueError):
            raise ValueError("after and wait are numbers") from None
        return from_node, ticket, after, wait

    def open_push(self, params: dict) -> tuple:
        """A ``federated_result`` request: (from_node, the signed results)."""
        from_node = params.get("from_node")
        enc = params.get("encrypted_request")
        if not from_node or not isinstance(enc, dict):
            raise ValueError("federated_result requires from_node and encrypted_request")
        key = self.sessions.get(from_node)
        if key is None:
            raise ValueError("no ECDH session for sender (federated_key_exchange required first)")
        results = open_session_payload(key, enc, session_id_for(self.node_id, from_node)).get("results")
        if not isinstance(results, list) or not results:
            raise ValueError("federated_result requires a non-empty list of results")
        if len(results) > MAX_RESULTS_KEPT:
            raise ValueError(f"at most {MAX_RESULTS_KEPT} results per push")
        return from_node, results

    def seal(self, from_node: str, payload: dict) -> dict:
        """Encrypt an answer under the session with ``from_node``."""
        return encrypt_request(self.sessions[from_node], session_id_for(self.node_id, from_node),
                               payload)

    def forward(self, params: dict, now: Optional[float] = None) -> dict:
        from_node = params.get("from_node")
        enc = params.get("encrypted_request")
        if not from_node or not isinstance(enc, dict):
            raise ValueError("federated_forward requires from_node and encrypted_request")
        key = self.sessions.get(from_node)
        if key is None:
            raise ValueError("no ECDH session for sender (federated_key_exchange required first)")

        nonce = bytes.fromhex(enc.get("nonce", ""))
        if len(nonce) != 12:
            raise ValueError("nonce must be 12 bytes")
        # Re-derive and enforce the session-id AAD so ciphertext bound to a
        # different session fails authentication rather than decrypting.
        expected_session_id = session_id_for(self.node_id, from_node)
        claimed = enc.get("session_id", expected_session_id)
        if claimed != expected_session_id:
            raise ValueError("session_id mismatch")
        plaintext = decrypt_session(
            key, nonce, bytes.fromhex(enc.get("encrypted_data", "")),
            bytes.fromhex(enc.get("tag", "")), expected_session_id)
        request = json.loads(plaintext)

        # Forwarding proof: signature/pinning, target + from_node binding, expiry,
        # single-use nonce (the validator's cache persists for this connection).
        proof = self.validator.verify(request["auth_proof"], from_node, now=now)
        # The proof is for one task: the one whose hash it carries. Without this check, a proof
        # signed for a harmless task would carry any other.
        if not isinstance(request.get("task"), dict) or \
                proof.get("task_hash") not in task_hashes(request["task"]):
            raise ValueError("proof is not for this task (task_hash mismatch)")

        # Forwarded client token (RS256), when an issuer key is configured.
        client_jwt = proof.get("client_jwt", "")
        client_user = None
        claims = None
        if self.issuer_pem:
            claims = verify_rs256_token(self.issuer_pem, client_jwt)
            client_user = claims.get("user")

        # The security context (spec §6): the narrowed scope the delegation chain grants, never
        # the raw client token. The proof commits to the chain tip, so a chain cannot be swapped
        # under a valid proof.
        context = self._context(request, proof, client_jwt, claims, from_node, now)

        task = request["task"]
        if context is not None:
            authorize_task(context, task)
        metadata = request.get("forwarding_metadata", {})
        metadata = dict(metadata) if isinstance(metadata, dict) else {}
        metadata.pop("delegation", None)          # only ever what this node verified
        metadata.pop("delegation_context", None)
        metadata.pop("reply", None)
        # §9: a reply ticket, bound to the proof like the chain
        reply = request.get("reply")
        if reply is not None:
            if not proof.get("reply_tip") or reply_tip(reply) != proof["reply_tip"]:
                raise ValueError("reply ticket does not match the proof's reply_tip")
            check_reply(reply, from_node, now)
            metadata["reply"] = {**reply, "task_hash": proof["task_hash"]}
        elif proof.get("reply_tip"):
            raise ValueError("proof names a reply_tip but no reply ticket was sent")
        metadata["from_node"] = from_node          # the verified sender, not the sender's word
        if context is not None:
            metadata["delegation"] = context.summary()
            # To delegate a sub-task further: forward_request(..., context=metadata["delegation_context"])
            metadata["delegation_context"] = context
        if self._dispatch is not None:
            # the hook runs what it knows; NotImplemented: acknowledged as below
            result = self._dispatch(task, client_user, metadata)
            if result is not NotImplemented:
                return result

        now2 = time.time() if now is None else now
        out = {
            "status": "success",
            "processed_by": self.node_id,
            "processed_at": float(now2),
            "task_type": task.get("type"),
            "client": client_user,
        }
        if context is not None:
            out["scope"] = context.scope
            out["forwarding_chain"] = context.path if context.chain else [from_node, self.node_id]
        return out

    def _context(self, request: dict, proof: dict, client_jwt: str, claims: Optional[dict],
                 from_node: str, now: Optional[float]) -> Optional[DelegationContext]:
        """The context a forwarded request runs in, or None when nothing can be checked (an older
        peer without a chain, and no issuer key to read the token's own scope with)."""
        chain = request.get("delegation_chain")
        tip = proof.get("chain_tip", "")
        if chain is not None:
            if not tip:
                raise ValueError("delegation chain sent without a chain_tip in the proof")
            if not isinstance(chain, list) or not chain or not isinstance(chain[-1], dict) \
                    or link_hash(chain[-1]) != tip:
                raise ValueError("delegation chain does not match the proof's chain_tip")
            # Without an issuer key the token's own claims are not verified, but every link still
            # is: the forwarders' narrowing holds, measured from the scope the token states.
            return verify_delegation_chain(
                self.validator, client_jwt,
                claims if claims is not None else token_claims_unverified(client_jwt),
                chain, from_node, now=now)
        if tip:
            raise ValueError("proof names a chain_tip but no delegation chain was sent")
        if self.require_delegation_chain:
            raise ValueError("this node requires a delegation chain")
        if claims is None:
            return None
        # Single hop from an older peer: the token's own scope — but only from the node the token
        # was handed to, when it names one.
        context = root_context(client_jwt, claims)
        if context.origin and context.origin != from_node:
            raise ValueError("a request without a delegation chain must come from the token's "
                             f"origin node {context.origin!r}")
        return context


# ───────────────────────── sender (client side) ────────────────────────────
def build_signed_proof(client_jwt: str, task: dict, target_node: str, forwarder_node: str, *,
                       hmac_secret: Optional[str] = None, private_key_pem=None,
                       now: Optional[float] = None, chain_tip: str = "",
                       reply_tip: str = "") -> dict:
    """Build + sign a forwarding proof bound to ``target_node`` (and to the tip of the delegation
    chain sent with it, when there is one). Uses PS256 when a private key is given (unforgeable
    per-node), else the shared-secret HMAC."""
    now = time.time() if now is None else now
    task_hash = hashlib.sha256(json.dumps(task, sort_keys=True).encode()).hexdigest()
    proof = {
        "client_jwt": client_jwt,
        "forwarded_by": forwarder_node,
        "forwarded_at": now,
        "task_hash": task_hash,
        "forwarded_to": target_node,
        "nonce": str(uuid.uuid4()),
        "expires_at": now + 300,
    }
    if chain_tip:
        # Only when a chain travels with the request, so chain-less proofs keep their form.
        proof["chain_tip"] = chain_tip
    if reply_tip:
        proof["reply_tip"] = reply_tip  # likewise, only with a reply ticket (§9)
    canonical = canonical_proof(proof)
    if private_key_pem is not None:
        return {"proof": proof, "signature": sign_ps256_proof(private_key_pem, canonical), "sig_alg": "PS256"}
    if hmac_secret is None:
        raise ValueError("build_signed_proof needs hmac_secret or private_key_pem")
    return {"proof": proof, "signature": hmac_sign_proof(hmac_secret, canonical), "sig_alg": "HS256"}


async def forward_request(invoke: Callable[..., Awaitable[Any]], node_id: str, target_node: str,
                          task: dict, client_jwt: Optional[str] = None, *,
                          hmac_secret: Optional[str] = None, private_key_pem=None,
                          context: Optional[DelegationContext] = None,
                          scope: Optional[dict] = None, ttl: Optional[float] = None,
                          reply: Optional[dict] = None, inbox: Optional[ResultInbox] = None,
                          reply_until: Optional[float] = None,
                          reply_modes=("pull",)) -> Any:
    """Sender side of A2A federation over an ``invoke(tool_name, **params)``
    transport (e.g. :meth:`SMCPClient.invoke_tool`). Runs the ECDH key exchange,
    signs a delegation link and a forwarding proof, GCM-encrypts the request, and
    calls ``federated_forward`` on the downstream node. Returns the node's result.

    Start from the client token at the node it was handed to, or pass the ``context`` a
    forwarded request arrived with (``metadata["delegation_context"]``) to delegate further.
    ``scope`` narrows what ``target_node`` may do (None keeps the current scope); ``ttl``
    shortens how long it may. A token without federation claims (permissions, exp) is forwarded
    without a chain, as older nodes did.

    ``inbox`` (§9): send a new reply ticket (``reply_until``, ``reply_modes``; or the ``reply``
    given) and issue it there before the request leaves, so results polled or pushed for it are
    accepted. The ticket is in the answer's ``reply``; it is forgotten again if the call fails."""
    if context is None:
        if client_jwt is None:
            raise ValueError("forward_request needs a client_jwt or a delegation context")
        try:
            context = root_context(client_jwt, token_claims_unverified(client_jwt))
        except ValueError:
            context = None
    chain: list = []
    if context is not None:
        client_jwt = context.client_jwt
        link = delegate(context, node_id, target_node, scope=scope, ttl=ttl,
                        hmac_secret=hmac_secret, private_key_pem=private_key_pem)
        chain = context.chain + [link]
    elif scope is not None:
        raise ValueError("narrowing a scope needs a client token with federation claims")

    if inbox is not None and reply is None:
        reply = new_reply(node_id, accept_until=reply_until, modes=reply_modes)

    ephemeral, my_pub_hex = initiator_ecdh_start()
    ke = await invoke("federated_key_exchange", peer_node=node_id, peer_pub_hex=my_pub_hex)
    peer_pub_hex = ke["peer_pub_hex"]
    key = initiator_ecdh_finish(ephemeral, peer_pub_hex, node_id, target_node)

    signed = build_signed_proof(client_jwt, task, target_node, node_id,
                                hmac_secret=hmac_secret, private_key_pem=private_key_pem,
                                chain_tip=link_hash(chain[-1]) if chain else "",
                                reply_tip=reply_tip(reply) if reply else "")
    payload = {
        "task": task,
        "auth_proof": signed,
        "forwarding_metadata": {
            "original_client": context.user if context is not None else None,
            "forwarding_path": [l["link"]["delegator"] for l in chain] if chain else [node_id],
            "task_id": task.get("task_id", str(uuid.uuid4())),
            "timestamp": time.time(),
        },
    }
    if chain:
        payload["delegation_chain"] = chain
    if reply:
        payload["reply"] = reply  # §9: results come back for this ticket
    enc = encrypt_request(key, session_id_for(node_id, target_node), payload)
    if inbox is None or not reply:
        return await invoke("federated_forward", from_node=node_id, encrypted_request=enc)
    inbox.issue(target_node, signed["proof"]["task_hash"], reply)
    try:
        return await invoke("federated_forward", from_node=node_id, encrypted_request=enc)
    except BaseException:
        inbox.forget(reply["ticket"])
        raise
