"""SMCP server adapter — serve ZettelMemory tools over the authenticated,
encrypted SMCP channel (version 3, and 4.0 when an identity key is set).

Any SMCP client (terminal agents, remote-execution agents, gateway tunnels)
can consume this server; tools surface client-side as
``smcp__<node>__memory_store`` etc.  Namespace binding is derived from the
authenticated identity: each API key maps to a namespace, the namespace is
embedded in the JWT issued at auth, and every tool call is scoped to it.  A
client-supplied ``namespace`` parameter is ignored.

Run (SMCP 4.0 only: no shared secret; docs/deployment.md for a full setup):
    export ZETTEL_SMCP_V4_ONLY=1 ZETTEL_SMCP_IDENTITY_KEY=server.key
    export ZETTEL_SMCP_API_KEY=<api key>
    python -m zettelkasten_memory.adapters.smcp_server --persist memory.bin --encrypt
    # clients: python -m zettelkasten_memory.adapters.smcp_client (pins the logged server key)

Run (SMCP 3 as well):
    export ZETTEL_SMCP_SECRET_KEY=<shared secret>       # Fernet/HMAC channel
    export ZETTEL_SMCP_API_KEY=<api key>                # single tenant, or:
    export ZETTEL_SMCP_API_KEYS="key1=ns1,key2=ns2"     # multi-tenant map
    python -m zettelkasten_memory.adapters.smcp_server --persist memory.bin --encrypt

All secrets come from environment variables (never CLI flags):
    ZETTEL_SMCP_IDENTITY_KEY  this server's Ed25519 key file (made on first use; its
                             public key is logged for clients to pin): turns on 4.0
    ZETTEL_SMCP_V4_ONLY      refuse version 3 (then no SECRET_KEY is needed)
    ZETTEL_SMCP_CLIENT_KEYS  api_key=<client public key hex> pairs: that API key works
                             only from a 4.0 session whose client proved that key
    ZETTEL_SMCP_REQUIRE_CLIENT_KEY  refuse 4.0 clients that prove no key
    ZETTEL_SMCP_SECRET_KEY   shared secret for the version 3 channel (required
                             unless V4_ONLY)
    ZETTEL_SMCP_JWT_SECRET   session-token (HS256) secret, independent of the channel
                             secret. Unset: derived from the identity key (every
                             process with the same server.key accepts the same
                             tokens), else kept in <store>.tokens, else random
                             per process
    ZETTEL_SMCP_KDF_SALT     per-deployment KDF salt (must match clients)
    ZETTEL_SMCP_API_KEY      single API key bound to ZETTEL_NAMESPACE/default
    ZETTEL_SMCP_API_KEYS     comma-separated key=namespace pairs
    ZETTEL_SMCP_DELEGATE_KEYS  comma-separated API keys of trusted front ends
                             (a gateway that authenticates the callers itself):
                             they may pass `namespace` with each call; every
                             other key stays bound to its own namespace
    ZETTEL_SMCP_ADMIN_KEYS   comma-separated API keys that may also delete in a
                             protected namespace (an admin key is a delegate)
    ZETTEL_SMCP_PROTECTED_NAMESPACES  comma-separated namespaces nobody but an
                             admin key may delete from (memory_delete,
                             memory_clear, memory_prune without dry_run):
                             what a whole team shares. Nothing that looks like
                             personal data (email, phone, card number) is
                             stored there.
    ZETTEL_SMCP_NAMESPACE_CAP  most memories one (unprotected) namespace keeps;
                             beyond it its own least valuable go (0 = no cap)
    ZETTEL_SMCP_PROTECTED_CAP  most memories a protected namespace takes; when
                             full a store is refused, nothing is dropped (0 = no cap)
    ZETTEL_SMCP_DOCUMENT_NAMESPACES  comma-separated namespace prefixes (e.g.
                             `docs.`): namespaces that hold indexed documents.
                             They accept personal data (the gateway masks it
                             before a model sees it) and, when full, refuse new
                             stores rather than forget — nothing is dropped.
    ZETTEL_SMCP_DOCUMENT_CAP  most memories a document namespace keeps (0 = no cap)
    ZETTEL_SMCP_HUB          the agent hub (smcp_hub): agent_* tools for presence,
                             mailboxes and delegated tasks between the agents
    ZETTEL_SMCP_AGENTS       api_key=agent_name pairs (a key without one is known
                             by its namespace)
    ZETTEL_SMCP_HUB_POLICY   who may message/delegate to whom: JSON or a JSON file,
                             `same-namespace` or `open` (unset: same-namespace when
                             the server serves several namespaces, else open)
    ZETTEL_SMCP_HUB_STATE / HUB_AUDIT  files (default <store>.hub, <hub>.audit.jsonl)
    ZETTEL_SMCP_HUB_AUDIT_SINK  a copy of every audit entry off the host: file:PATH,
                             syslog://host:514, syslog+tcp://host:port or https://URL
                             (bearer token: ZETTEL_SMCP_HUB_AUDIT_SINK_TOKEN)
    ZETTEL_SMCP_HUB_MAX_BYTES / HUB_INBOX_LIMIT / HUB_MAX_TTL  limits (64 KiB,
                             1000 unread, 30 days)
    ZETTEL_SMCP_FEDERATION_USERS  user=namespace pairs: where a forwarded memory
                             task of that (verified) user runs
    ZETTEL_SMCP_FEDERATION_KEY  this node's RSA proof key (PEM path): signs the results it
                             sends back for forwarded tasks (A2A §9) with PS256; without it,
                             HS256 with ZETTEL_SMCP_FEDERATION_HMAC_SECRET
    ZETTEL_SMCP_HOST/PORT    bind address (default 127.0.0.1:8765)
    ZETTEL_SMCP_REUSE_PORT   let several server processes listen on one port (Linux,
                             BSD; they share the store, the hub and the nonces)
    ZETTEL_SMCP_TOKEN_TTL    JWT lifetime seconds (default 3600)
    ZETTEL_SMCP_MAX_SKEW     accepted message-timestamp skew (default 300, 0=off)
    ZETTEL_SMCP_MAX_MESSAGE_BYTES  websocket frame cap (default 1 MiB)
    (SMCP_* and SCP_* prefixes are accepted as fallbacks for each of these.)

Plus the shared memory settings: ZETTEL_MEMORY_KEY (encryption at rest),
ZETTEL_PII_KEY (camouflage), ZETTEL_NAMESPACE, ZETTEL_MAX_CONTENT_BYTES.

There is no TLS termination here: bind to loopback or a cluster-internal
address, or front with a TLS-terminating proxy/tunnel (deploy/).  The SMCP
envelope itself encrypts and authenticates every payload.  ``GET /healthz`` on
the same port answers status, node id and protocol versions.
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import hmac as _hmac
import json
import logging
import os
import secrets
import time
from dataclasses import dataclass, field
from typing import Any, Mapping

from zettelkasten_memory.adapters import _tools
from zettelkasten_memory.adapters.smcp_protocol import (
    PROTOCOL_VERSION,
    ReplayGuard,
    SMCPCrypto,
    SMCPProtocolError,
    make_message,
    parse_message,
)
from zettelkasten_memory.camouflage import detect as detect_pii
from zettelkasten_memory.core import ZettelMemory
from zettelkasten_memory.storelock import StoreConflictError, StoreLockedError

logger = logging.getLogger(__name__)


import re as _re

# A namespace a delegate key may name: short, and nothing that could be a path.
_NAMESPACE_RE = _re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,63}")


def _deletes(tool_name: str, parameters: dict[str, Any]) -> bool:
    """Whether this call removes memories (refused in a protected namespace
    unless an admin key makes it)."""
    if tool_name in ("memory_delete", "memory_clear"):
        return True
    return tool_name in ("memory_prune", "memory_erase") and not bool(
        parameters.get("dry_run", True)
    )


@dataclass
class _Wait:
    """Returned instead of a reply when the caller asked to wait for something (mail in an
    inbox, a task to change): the connection waits until ``ready()`` or the time is up,
    woken whenever ``key`` changes, then answers with ``then()``. A waiting call does not
    hold up the connection's other requests (SMCP 4.0)."""

    key: str
    timeout: float
    ready: Any  # () -> bool
    then: Any   # () -> the reply (or, from the federation hook, the result)


#: calls one connection may have waiting at once; more are answered at once
MAX_WAITS_PER_CONNECTION = 16


def _protocol_major(version: str) -> str:
    """MAJOR component of a ``"<major>.<minor>"`` protocol version string.

    Version negotiation compares MAJOR only (SMCP_PROTOCOL.md): a future ``3.x``
    interoperates with ``3.0`` while a different major (``2.x``/``4.x``) is rejected."""
    return str(version).split(".", 1)[0].strip()


def _read_file(path: str) -> str:
    if not path:
        return ""
    with open(os.path.expanduser(path), encoding="utf-8") as fh:
        return fh.read()


def _env(name: str, env: Mapping[str, str], default: str = "") -> str:
    """Read config with prefix precedence: ZETTEL_SMCP_* > SMCP_* > SCP_*."""
    for prefix in ("ZETTEL_SMCP_", "SMCP_", "SCP_"):
        value = env.get(prefix + name)
        if value:
            return value
    return default


@dataclass
class SMCPServerConfig:
    host: str = "127.0.0.1"
    port: int = 8765
    node_id: str = "zettel-memory"
    secret_key: str = ""
    jwt_secret: str = ""  # empty -> from the identity key, else <store>.tokens, else random
    kdf_salt: str = ""
    api_keys: dict[str, str] = field(default_factory=dict)  # api_key -> namespace
    # API keys of trusted front ends (a gateway that authenticates the real
    # callers itself) which may name the namespace of each call. Every other
    # key stays bound to its own namespace.
    delegate_keys: frozenset[str] = frozenset()
    # API keys that may also delete in a protected namespace (each is a delegate).
    admin_keys: frozenset[str] = frozenset()
    # Namespaces only an admin key may delete from: everybody stores and reads,
    # nobody's agent can empty what the whole team relies on.
    protected_namespaces: frozenset[str] = frozenset()
    # Namespace prefixes that hold indexed documents (e.g. `docs.`). They accept
    # personal data (the gateway masks it before a model sees it) and refuse rather
    # than forget when full, so nothing silently disappears.
    document_namespaces: frozenset[str] = frozenset()
    # Caps per namespace (0 = none). An ordinary namespace (a person's memory) forgets
    # its own least valuable memories beyond its cap; a protected one (a team's,
    # curated) refuses new ones instead, so nothing anybody relies on vanishes.
    namespace_cap: int = 0
    protected_cap: int = 0
    document_cap: int = 0
    token_ttl: int = 3600
    max_skew: float = 300.0
    max_message_bytes: int = 1_048_576
    # A2A federation (receiver side). Off by default; when enabled the server
    # accepts federated_key_exchange / federated_forward (invoked as tool_invoke
    # per the SMCP A2A spec) so zettel can be a federation peer like malgra.
    federation_enabled: bool = False
    federation_hmac_secret: str = ""       # HMAC proof-fallback secret (empty -> jwt_secret)
    federation_issuer_pem: str = ""        # RS256 client-token issuer PUBLIC key PEM (verify-only)
    federation_peer_keys: dict[str, str] = field(default_factory=dict)  # node_id -> proof PEM
    federation_strict: bool = False        # require ALL proofs to be PS256
    federation_private_pem: str = ""       # this node's RSA proof key (PEM): signs §9 results
    # Refuse forwarded requests without a signed delegation chain (SMCP spec §6). Off by
    # default so older peers still interoperate under the client token's own scope.
    federation_require_chain: bool = False
    # SMCP 4.0 (SMCP protocol §10): this node's Ed25519 key file (made on first use). Set, 4.0
    # handshakes are answered next to version 3; v4_only refuses version 3 (then no secret_key).
    identity_key: str = ""
    v4_only: bool = False
    # API key -> client keys (hex): that API key is accepted only in a 4.0 session whose client
    # proved one of these keys (e.g. a gateway's instance key; two while it rotates its key), so the
    # API key alone is of no use.
    client_keys: dict[str, list[str]] = field(default_factory=dict)
    require_client_key: bool = False
    # The agent hub (smcp_hub): registry, mailboxes, delegated tasks between the agents of
    # this server. An agent's name is its key's entry in `agents`, else its namespace.
    hub_enabled: bool = False
    agents: dict[str, str] = field(default_factory=dict)  # api_key -> agent name
    hub_policy: str = ""        # JSON, a JSON file, same-namespace or open; empty: see _build_hub
    hub_state: str = ""         # empty: <persist path>.hub (in memory without a store file)
    hub_audit: str = ""         # empty: <hub state>.audit.jsonl (in memory without one)
    hub_audit_sink: str = ""    # file:PATH, syslog://host:port, https://URL: a copy off the host
    hub_audit_sink_token: str = ""
    reuse_port: bool = False    # several processes on one port (they share every file)
    hub_max_bytes: int = 65_536
    hub_inbox_limit: int = 1_000
    hub_max_ttl: float = 30 * 86_400.0
    # Forwarded memory tasks run in the namespace mapped to the client token's user.
    federation_users: dict[str, str] = field(default_factory=dict)  # user -> namespace

    @classmethod
    def from_env(cls, env: Mapping[str, str] | None = None) -> "SMCPServerConfig":
        env = env if env is not None else os.environ
        secret_key = _env("SECRET_KEY", env)
        v4_only = _env("V4_ONLY", env).lower() in ("1", "true", "yes")
        identity_key = _env("IDENTITY_KEY", env)
        if v4_only and not identity_key:
            raise SystemExit("ZETTEL_SMCP_V4_ONLY needs ZETTEL_SMCP_IDENTITY_KEY (the server's SMCP 4.0 key)")
        if not secret_key and not v4_only:
            raise SystemExit(
                "ZETTEL_SMCP_SECRET_KEY is required (the SMCP channel encrypts "
                "and authenticates every payload with it), or ZETTEL_SMCP_V4_ONLY "
                "with ZETTEL_SMCP_IDENTITY_KEY"
            )

        api_keys: dict[str, str] = {}
        multi = _env("API_KEYS", env)
        if multi:
            for pair in multi.split(","):
                pair = pair.strip()
                if not pair:
                    continue
                if "=" not in pair:
                    raise SystemExit("ZETTEL_SMCP_API_KEYS entries must be key=namespace pairs")
                key, ns = pair.split("=", 1)
                api_keys[key.strip()] = ns.strip() or "default"
        single = _env("API_KEY", env)
        if single:
            api_keys[single] = env.get(_tools.ENV_NAMESPACE, "default") or "default"
        if not api_keys:
            raise SystemExit(
                "set ZETTEL_SMCP_API_KEY or ZETTEL_SMCP_API_KEYS — the server "
                "refuses to run without client authentication"
            )

        # The session-token key is never derived from the channel secret (every version 3
        # client holds that, and could forge tokens for another namespace with it). Unset, the
        # server derives one from its identity key or keeps a random one next to the store
        # (ZettelSMCPServer._token_secret), so replicas sharing those agree without a setting.
        jwt_secret = _env("JWT_SECRET", env)

        client_keys: dict[str, list[str]] = {}
        for pair in _env("CLIENT_KEYS", env).split(","):
            pair = pair.strip()
            if not pair:
                continue
            key, _, ck = pair.rpartition("=")
            if not key or len(ck) != 64:
                raise SystemExit("ZETTEL_SMCP_CLIENT_KEYS entries must be api_key=<64 hex> pairs "
                                 "(repeat an api_key to accept several client keys)")
            if key not in api_keys:
                raise SystemExit("ZETTEL_SMCP_CLIENT_KEYS names a key that is not an API key")
            client_keys.setdefault(key, []).append(ck.lower())   # repeat a key for several

        delegates = frozenset(k.strip() for k in _env("DELEGATE_KEYS", env).split(",") if k.strip())
        if delegates - set(api_keys):
            raise SystemExit("ZETTEL_SMCP_DELEGATE_KEYS names a key that is not an API key")
        admins = frozenset(k.strip() for k in _env("ADMIN_KEYS", env).split(",") if k.strip())
        if admins - set(api_keys):
            raise SystemExit("ZETTEL_SMCP_ADMIN_KEYS names a key that is not an API key")
        delegates = delegates | admins
        protected = frozenset(n.strip() for n in _env("PROTECTED_NAMESPACES", env).split(",") if n.strip())
        documents = frozenset(p.strip() for p in _env("DOCUMENT_NAMESPACES", env).split(",") if p.strip())
        mode = _env("MODE", env)
        if mode and mode.lower() != "simple":
            raise SystemExit(
                f"SMCP mode {mode!r} is not supported yet: only the default "
                "mode (API key -> JWT over the encrypted channel) is implemented"
            )

        # A2A federation (receiver side), all optional. PEM values are file paths
        # here and are read into memory so the config carries the key material.
        fed_enabled = _env("FEDERATION", env).lower() in ("1", "true", "yes")
        fed_issuer_pem = ""
        issuer_path = _env("FEDERATION_ISSUER_KEY", env)
        if issuer_path:
            with open(issuer_path, "r", encoding="utf-8") as fh:
                fed_issuer_pem = fh.read()
        fed_peer_keys: dict[str, str] = {}
        peer_spec = _env("FEDERATION_PEER_KEYS", env)
        if peer_spec:
            for pair in peer_spec.split(","):
                pair = pair.strip()
                if not pair:
                    continue
                if "=" not in pair:
                    raise SystemExit("ZETTEL_SMCP_FEDERATION_PEER_KEYS entries must be node_id=pem_path pairs")
                nid, path = pair.split("=", 1)
                with open(path.strip(), "r", encoding="utf-8") as fh:
                    fed_peer_keys[nid.strip()] = fh.read()

        def pairs(name: str, what: str) -> dict[str, str]:
            out: dict[str, str] = {}
            for pair in _env(name, env).split(","):
                pair = pair.strip()
                if not pair:
                    continue
                key, sep, value = pair.rpartition("=")
                if not sep or not key.strip() or not _NAMESPACE_RE.fullmatch(value.strip()):
                    raise SystemExit(f"ZETTEL_SMCP_{name} entries must be {what} pairs")
                out[key.strip()] = value.strip()
            return out

        agents = pairs("AGENTS", "api_key=agent_name")
        if set(agents) - set(api_keys):
            raise SystemExit("ZETTEL_SMCP_AGENTS names a key that is not an API key")
        hub_enabled = _env("HUB", env).lower() in ("1", "true", "yes")
        hub_policy = _env("HUB_POLICY", env)
        if hub_enabled:
            from zettelkasten_memory.adapters.smcp_hub import HubPolicy

            try:
                HubPolicy.from_setting(hub_policy)   # refuse to start with a broken policy
            except (OSError, ValueError) as exc:
                raise SystemExit(f"ZETTEL_SMCP_HUB_POLICY: {exc}")

        return cls(
            host=_env("HOST", env, "127.0.0.1"),
            port=int(_env("PORT", env, "8765")),
            node_id=_env("NODE_ID", env, "zettel-memory"),
            secret_key=secret_key,
            jwt_secret=jwt_secret,
            kdf_salt=_env("KDF_SALT", env),
            api_keys=api_keys,
            delegate_keys=delegates,
            admin_keys=admins,
            protected_namespaces=protected,
            document_namespaces=documents,
            namespace_cap=int(_env("NAMESPACE_CAP", env, "0") or 0),
            protected_cap=int(_env("PROTECTED_CAP", env, "0") or 0),
            document_cap=int(_env("DOCUMENT_CAP", env, "0") or 0),
            token_ttl=int(_env("TOKEN_TTL", env, "3600")),
            max_skew=float(_env("MAX_SKEW", env, "300")),
            max_message_bytes=int(_env("MAX_MESSAGE_BYTES", env, str(1_048_576))),
            federation_enabled=fed_enabled,
            federation_hmac_secret=_env("FEDERATION_HMAC_SECRET", env),
            federation_issuer_pem=fed_issuer_pem,
            federation_peer_keys=fed_peer_keys,
            federation_strict=_env("FEDERATION_STRICT", env).lower() in ("1", "true", "yes"),
            federation_private_pem=_read_file(_env("FEDERATION_KEY", env)),
            federation_require_chain=_env("FEDERATION_REQUIRE_CHAIN", env).lower() in ("1", "true", "yes"),
            identity_key=identity_key,
            v4_only=v4_only,
            client_keys=client_keys,
            require_client_key=_env("REQUIRE_CLIENT_KEY", env).lower() in ("1", "true", "yes"),
            hub_enabled=hub_enabled,
            agents=agents,
            hub_policy=hub_policy,
            hub_state=_env("HUB_STATE", env),
            hub_audit=_env("HUB_AUDIT", env),
            hub_audit_sink=_env("HUB_AUDIT_SINK", env),
            hub_audit_sink_token=_env("HUB_AUDIT_SINK_TOKEN", env),
            reuse_port=_env("REUSE_PORT", env).lower() in ("1", "true", "yes"),
            hub_max_bytes=int(_env("HUB_MAX_BYTES", env, "65536")),
            hub_inbox_limit=int(_env("HUB_INBOX_LIMIT", env, "1000")),
            hub_max_ttl=float(_env("HUB_MAX_TTL", env, str(30 * 86_400))),
            federation_users=pairs("FEDERATION_USERS", "user=namespace"),
        )


class ZettelSMCPServer:
    """Serves the memory tools (``_tools.TOOL_SPECS``) over SMCP 3 and 4.0."""

    def __init__(
        self,
        memory: ZettelMemory,
        config: SMCPServerConfig,
        persist_path: str | None = None,
        *,
        encrypt: bool | str = "auto",
    ) -> None:
        try:
            import jwt as _jwt  # noqa: F401
            import websockets  # noqa: F401
        except ImportError as exc:  # pragma: no cover
            raise ImportError(
                "the SMCP server requires websockets, cryptography, and PyJWT. "
                "Install with: pip install 'zettelkasten-memory[smcp]'"
            ) from exc

        self.memory = memory
        self.config = config
        if config.namespace_cap or config.protected_cap:
            # the caps per namespace decide; the store-wide cap would otherwise drop
            # memories across namespaces once their sum reached it
            memory.max_zettels = max(memory.max_zettels, 10_000_000)
        self.persist_path = persist_path
        self.encrypt = encrypt
        # a 4.0-only server has no shared secret: version 3 keys nobody knows
        self.crypto = SMCPCrypto(config.secret_key or secrets.token_urlsafe(32), config.kdf_salt)
        from zettelkasten_memory.adapters import smcp_v4 as _v4
        self._v4 = _v4
        self.identity = (_v4.load_or_create_identity(os.path.expanduser(config.identity_key))
                         if config.identity_key else None)
        # set only while one SMCP 4.0 message is handled (the handlers are synchronous)
        self._plain = False
        self._conn_key: str | None = None
        self._rid = ""
        # Independent of the channel secret by design. Explicit, or derived from what every
        # process of this server shares anyway (see _token_secret).
        self._jwt_secret = config.jwt_secret or self._token_secret()
        # Reading a memory changes it too (access count, recency, reinforcement). Those
        # changes are saved in the background rather than on every search, and once more
        # when the server stops, so "what is used most" survives a restart.
        self._reads_dirty = False
        self.read_flush_secs = 30.0
        # Forwarding-proof nonces, shared by every connection's receiver: a proof used on one
        # connection is used up on all of them (kept until the proof expires); with a store
        # file, by every server process sharing it too.
        self._fed_nonces: Any = {}
        if persist_path and config.federation_enabled:
            from zettelkasten_memory.adapters.smcp_federation import SharedNonces

            self._fed_nonces = SharedNonces(f"{persist_path}.fednonces")
        # calls waiting for something: "mail:<agent>" / "task:<id>" / "result:<ticket>"
        # -> [(loop, future)]
        self._waiters: dict[str, list] = {}
        self.hub = self._build_hub() if config.hub_enabled else None
        # A2A §9, sender side: reply tickets this node sent with tasks it forwarded (pass it to
        # forward_request(inbox=...)), and the results accepted for them, whether polled or
        # pushed here with federated_result. Held by this process, in memory.
        self.federation_results = None
        if config.federation_enabled:
            from zettelkasten_memory.adapters.smcp_federation import ProofValidator, ResultInbox

            validator = ProofValidator(config.node_id,
                                       config.federation_hmac_secret or self._jwt_secret,
                                       config.federation_strict)
            for nid, pem in config.federation_peer_keys.items():
                validator.register_peer_public_key(nid, pem)
            self.federation_results = ResultInbox(config.node_id, validator)

    def _token_secret(self) -> str:
        """The session-token key when none is configured, the same in every process that
        shares this server's identity key (or, without one, its store), and across restarts.

        From the identity key: HKDF-SHA256 with its own label, so it is neither the key nor
        anything a client sees. Without one: a random key in ``<store>.tokens`` (0600, made
        once under the store's lock). Without either: random for this process (outstanding
        tokens end with it; clients re-authenticate)."""
        if self.identity is not None:
            from cryptography.hazmat.primitives import hashes, serialization
            from cryptography.hazmat.primitives.kdf.hkdf import HKDF

            raw = self.identity.private_bytes(
                serialization.Encoding.Raw,
                serialization.PrivateFormat.Raw,
                serialization.NoEncryption(),
            )
            return HKDF(algorithm=hashes.SHA256(), length=32, salt=None,
                        info=b"zettel-smcp session tokens v1").derive(raw).hex()
        if self.persist_path:
            from zettelkasten_memory.storelock import atomic_write, store_lock

            path = f"{self.persist_path}.tokens"
            with store_lock(path):
                try:
                    with open(path, encoding="ascii") as fh:
                        secret = fh.read().strip()
                    if len(secret) >= 64:
                        return secret
                except FileNotFoundError:
                    pass
                secret = secrets.token_hex(32)
                atomic_write(path, (secret + "\n").encode())
                return secret
        return secrets.token_urlsafe(32)

    def _build_hub(self):
        from zettelkasten_memory.adapters.smcp_hub import AgentHub, AuditLog, AuditSink, HubPolicy

        cfg = self.config
        state = cfg.hub_state or (f"{self.persist_path}.hub" if self.persist_path else "")
        audit = cfg.hub_audit or (f"{state}.audit.jsonl" if state else "")
        namespaces: dict[str, set[str]] = {}
        for key, ns in cfg.api_keys.items():
            namespaces.setdefault(cfg.agents.get(key, ns), set()).add(ns)
        several = len(set(cfg.api_keys.values())) > 1
        # Several namespaces are several tenants: by default their agents meet only their own.
        policy = HubPolicy.from_setting(cfg.hub_policy, "same-namespace" if several else "open")
        hub = AgentHub(
            policy,
            state_path=state or None,
            encrypt=self.encrypt,
            audit=AuditLog(audit or None, sink=AuditSink.from_setting(
                cfg.hub_audit_sink, cfg.hub_audit_sink_token or None)),
            agent_namespaces=namespaces,
            federated_namespaces=cfg.federation_users,
            max_bytes=cfg.hub_max_bytes,
            inbox_limit=cfg.hub_inbox_limit,
            max_ttl=cfg.hub_max_ttl,
        )
        hub.node_id = cfg.node_id
        if cfg.federation_enabled:
            hub.result_signer = self._sign_result
        hub.on_deliver = lambda agent: self._wake(f"mail:{agent}")
        hub.on_task_change = lambda task_id: self._wake(f"task:{task_id}")
        if hub.policy.open and several:
            logger.warning("agent hub with an open policy: every agent of this server may message "
                           "and delegate to every other, across namespaces")
        return hub

    def _agent_of(self, claims: dict[str, Any]) -> str:
        """The authenticated agent of a call: its key's agent name, else its namespace."""
        return str(claims.get("agt") or claims["ns"])

    def _acting_agent(self, claims: dict[str, Any], parameters: dict[str, Any]) -> str:
        """The agent a call is for: the authenticated one, or for a trusted front end (a delegate
        key) the one it names in ``as_agent`` (removed from ``parameters`` either way)."""
        named = parameters.pop("as_agent", None)
        if named is None or not claims.get("dlg"):
            return self._agent_of(claims)
        if not isinstance(named, str) or not _NAMESPACE_RE.fullmatch(named):
            raise ValueError("bad as_agent")
        return named

    def _wake(self, key: str) -> None:
        for loop, fut in self._waiters.pop(key, []):
            loop.call_soon_threadsafe(lambda f=fut: f.done() or f.set_result(None))

    async def _wait_for(self, key: str, timeout: float) -> None:
        loop = asyncio.get_running_loop()
        fut = loop.create_future()
        self._waiters.setdefault(key, []).append((loop, fut))
        try:
            await asyncio.wait_for(fut, timeout)
        except asyncio.TimeoutError:
            pass
        finally:
            waiters = self._waiters.get(key)
            if waiters and (loop, fut) in waiters:
                waiters.remove((loop, fut))
                if not waiters:
                    del self._waiters[key]

    async def _finish_wait(self, wait: _Wait) -> None:
        """Wait until ``wait`` is ready or its time is up (whatever wakes its key)."""
        deadline = time.monotonic() + wait.timeout
        while not wait.ready():
            left = deadline - time.monotonic()
            if left <= 0:
                return
            await self._wait_for(wait.key, left)

    async def wait_results(self, ticket: str, after: int = 0, timeout: float = 25.0) -> list:
        """The results accepted for one of this node's reply tickets after seq ``after``,
        waiting up to ``timeout`` seconds for one to be pushed here (A2A §9)."""
        inbox = self.federation_results
        if inbox is None:
            raise ValueError("federation is not enabled on this node")

        def new() -> list:
            record = inbox.tickets.get(ticket)
            return [m for m in record["results"] if m["seq"] > after] if record else []

        deadline = time.monotonic() + timeout
        while not new() and (left := deadline - time.monotonic()) > 0:
            await self._wait_for(f"result:{ticket}", left)
        return new()

    def _sign_result(self, msg: dict[str, Any]) -> dict[str, Any]:
        """Sign a §9 result message with this node's proof key (PS256), else the federation's
        HMAC secret: what peers check this node's forwarding proofs with."""
        from zettelkasten_memory.adapters.smcp_federation import sign_result

        return sign_result(msg, hmac_secret=self.config.federation_hmac_secret or self._jwt_secret,
                           private_key_pem=self.config.federation_private_pem or None)

    def _new_fed_receiver(self):
        """Build fresh per-connection federation state (ECDH sessions scoped to one
        connection, matching malgra's ConnState; the proof-nonce cache is shared by
        all connections). Receiver-only: verifies forwarded, token-authorized
        requests and their delegation chains, and acks with the narrowed scope."""
        from zettelkasten_memory.adapters.smcp_federation import FederationReceiver

        receiver = FederationReceiver(
            self.config.node_id,
            self.config.federation_hmac_secret or self._jwt_secret,
            issuer_pem=self.config.federation_issuer_pem or None,
            strict_asymmetric=self.config.federation_strict,
            seen_nonces=self._fed_nonces,
            require_delegation_chain=self.config.federation_require_chain,
            dispatch=self._fed_dispatch,
        )
        for nid, pem in self.config.federation_peer_keys.items():
            receiver.register_peer_public_key(nid, pem)
        return receiver

    def _fed_dispatch(self, task: dict[str, Any], user: str | None, metadata: dict[str, Any]) -> Any:
        """Run a verified forwarded task on this node.

        ``memory``: ``{"type": "memory", "tool": "memory_search", "parameters": {...}}`` in the
        namespace mapped to the token's user (FEDERATION_USERS; never a delete).
        ``agent``: ``{"type": "agent", "to": "<agent>", "task": "...", "input": {...}}`` becomes a
        hub task for that agent; ``agent_status`` (``task_id``) asks how it is going. With
        ``wait`` (seconds, at most 25) the answer waits: ``agent`` until the task is finished,
        ``agent_status`` until it changes after ``after`` (an ``updated_at`` already seen;
        default: now). The A2A protocol has no way back to the sender, so this is how a
        sender hears of a change without asking over and over.
        Only with a client token verified against the issuer key, inside the scope its delegation
        chain grants (the receiver has checked ``task:<type>`` and the tool already). Any other task
        type is acknowledged without running, as before."""
        from zettelkasten_memory.adapters.smcp_hub import GRANTABLE

        kind = task.get("type")
        if kind not in ("memory", "agent", "agent_status"):
            return NotImplemented
        if user is None or "delegation" not in metadata:
            raise PermissionError("this node runs forwarded tasks only for a client token it can "
                                  "verify (ZETTEL_SMCP_FEDERATION_ISSUER_KEY)")
        from_node = str(metadata.get("from_node") or "")
        if kind == "memory":
            tool = task.get("tool")
            if tool not in GRANTABLE:
                raise PermissionError(f"a forwarded memory task may use {sorted(GRANTABLE)}")
            namespace = self.config.federation_users.get(user)
            if namespace is None:
                raise PermissionError(f"no namespace on this node for user {user!r}")
            params = task.get("parameters") or {}
            if not isinstance(params, dict):
                raise ValueError("parameters must be an object")
            params = {k: v for k, v in params.items() if k not in ("namespace", "author", "task_id")}
            with _tools.session(self.memory, self.persist_path, self.encrypt):
                result = self._dispatch(tool, params, namespace, None, f"{user} via node:{from_node}")
            if self.hub is not None:
                self.hub.audit.record("federated_memory", agent=f"node:{from_node}/{user}",
                                      tool=tool, path=metadata["delegation"].get("path"))
            return {"status": "success", "processed_by": self.config.node_id, "result": result}
        if self.hub is None:
            raise PermissionError("the agent hub is not enabled on this node")
        from zettelkasten_memory.adapters.smcp_hub import MAX_WAIT, TERMINAL

        sender = f"node:{from_node}/{user}"
        try:
            wait = min(max(float(task.get("wait") or 0), 0.0), MAX_WAIT)
        except (TypeError, ValueError):
            raise ValueError("wait must be a number of seconds") from None
        reply = metadata.get("reply") if kind == "agent" else None
        if kind == "agent":
            path = metadata["delegation"].get("path") or [from_node]
            out = self.hub.external_delegate(sender, task, path, reply=reply)
            task_id, after = out["task_id"], None
        else:
            out = self.hub.external_status(sender, task.get("task_id"))
            task_id = out["id"]
            after = task.get("after")
            after = float(after) if isinstance(after, (int, float)) else out["updated_at"]

        def answer() -> dict[str, Any]:
            view = self.hub.external_status(sender, task_id)
            if kind == "agent":
                view = {"task_id": task_id, **view}
            done = {"status": "success", "processed_by": self.config.node_id, "result": view}
            if kind == "agent" and "reply" in out:
                done["reply"] = out["reply"]
            return done

        def ready() -> bool:
            view = self.hub.external_status(sender, task_id)
            if view["status"] in TERMINAL:
                return True
            return after is not None and view["updated_at"] > after

        if wait <= 0 or ready():
            if kind == "agent" and wait <= 0:
                done = {"status": "success", "processed_by": self.config.node_id,
                        "result": {k: v for k, v in out.items() if k != "reply"}}
                if "reply" in out:
                    done["reply"] = out["reply"]   # §9: results will come for this ticket
                return done
            return answer()
        return _Wait(f"task:{task_id}", wait, ready, answer)

    # -- message handlers ------------------------------------------------

    def _reply(self, msg_type: str, payload: dict[str, Any]) -> dict[str, Any]:
        if self._plain:
            if self._rid and "request_id" not in payload:
                # answers may come out of order (a call that waits does not hold up the
                # next), so each says which request it answers
                payload = {**payload, "request_id": self._rid}
            return {"type": msg_type, "payload": payload}    # the 4.0 session seals it
        return make_message(self.crypto, msg_type, payload)

    def _error(self, request_id: str, error: str) -> dict[str, Any]:
        return self._reply(
            "error", {"request_id": request_id, "error": error, "timestamp": time.time()}
        )

    def _handle_handshake(self, message: dict[str, Any]) -> dict[str, Any]:
        payload = message.get("payload") or {}
        # Version negotiation by MAJOR component: reject a genuinely incompatible peer
        # (2.x/4.x) rather than silently accepting it. A future 3.x still interoperates.
        client_version = str(payload.get("protocol_version", PROTOCOL_VERSION))
        if _protocol_major(client_version) != _protocol_major(PROTOCOL_VERSION):
            return self._error(
                message["id"],
                f"unsupported protocol version {client_version!r} "
                f"(server requires major {_protocol_major(PROTOCOL_VERSION)})",
            )
        return self._reply(
            "handshake",
            {
                "node_id": self.config.node_id,
                "protocol_version": PROTOCOL_VERSION,
                "capabilities_count": len(_tools.TOOL_SPECS),
                "encryption_enabled": True,
                # mutual auth: echo the client's nonce so it can confirm we
                # hold the shared secret and answered THIS handshake
                "client_nonce": str(payload.get("nonce", "")),
            },
        )

    def _handle_auth(self, message: dict[str, Any], conn: dict | None = None) -> dict[str, Any]:
        import jwt

        api_key = str((message.get("payload") or {}).get("api_key", ""))
        namespace = None
        delegate = admin = False
        agent = ""
        for configured, ns in self.config.api_keys.items():
            if _hmac.compare_digest(api_key, configured):
                namespace = ns
                admin = configured in self.config.admin_keys
                delegate = admin or configured in self.config.delegate_keys
                agent = self.config.agents.get(configured, ns)
                break
        if namespace is None:
            logger.warning("auth failed for connection")
            return self._error(message["id"], "Authentication failed")
        required = next((cks for k, cks in self.config.client_keys.items() if _hmac.compare_digest(api_key, k)), None)
        if isinstance(required, str):
            required = [required]
        if required is not None and not (self._plain and self._conn_key in required):
            logger.warning("auth refused: the API key needs its registered client key (SMCP 4.0)")
            return self._error(message["id"], "this key must come with its registered client key (SMCP 4.0)")

        now = int(time.time())
        token = jwt.encode(
            {
                "client_id": f"ns:{namespace}",
                "ns": namespace,
                # which key this is, without the key: recorded with what it writes
                "kid": "key:" + hashlib.sha256(api_key.encode()).hexdigest()[:12],
                "dlg": delegate,
                "adm": admin,
                "agt": agent,
                "permissions": ["tool_invoke", "discovery"],
                "iat": now,
                "exp": now + self.config.token_ttl,
            },
            self._jwt_secret,
            algorithm="HS256",
        )
        if conn is not None and self.hub is not None and conn.get("agent") != agent:
            # presence: this connection is now this agent's (re-auth on the same one counts once)
            if conn.get("agent"):
                self.hub.disconnected(conn["agent"])
            conn["agent"] = agent
            self.hub.connected(agent)
        return self._reply(
            "auth",
            {"status": "success", "token": token, "expires_in": self.config.token_ttl},
        )

    def _authorize(self, payload: dict[str, Any], permission: str) -> dict[str, Any] | None:
        """Verify the JWT (pinned to HS256) and required permission; return claims."""
        import jwt

        token = payload.get("token")
        if not token:
            return None
        try:
            claims = jwt.decode(token, self._jwt_secret, algorithms=["HS256"])
        except jwt.InvalidTokenError:
            return None
        if permission not in claims.get("permissions", []):
            return None
        if not claims.get("ns"):
            return None
        return claims

    def _handle_discovery(self, message: dict[str, Any]) -> dict[str, Any]:
        if self._authorize(message.get("payload") or {}, "discovery") is None:
            return self._error(message["id"], "Unauthorized")
        capabilities = {
            name: {
                "name": name,
                "description": spec["description"],
                "parameters": spec["parameters"],
                "auth_required": True,
            }
            for name, spec in _tools.TOOL_SPECS.items()
        }
        if self.config.federation_enabled:
            # A2A §9: results pushed back for the tasks this node forwarded with a reply ticket
            capabilities["federated_result"] = {
                "name": "federated_result",
                "description": "Results pushed back by a node this one forwarded a task to with "
                               "a reply ticket (SMCP A2A §9)",
                "parameters": {"from_node": {"type": "string", "required": True},
                               "encrypted_request": {"type": "object", "required": True}},
                "auth_required": True,
            }
        if self.config.federation_enabled and self.hub is not None:
            # A2A §9: a sender learns here that results come back for its reply tickets
            capabilities["federated_result_poll"] = {
                "name": "federated_result_poll",
                "description": "Results of a task forwarded here with a reply ticket (SMCP A2A "
                               "§9), for the node that forwarded it",
                "parameters": {"from_node": {"type": "string", "required": True},
                               "encrypted_request": {"type": "object", "required": True}},
                "auth_required": True,
            }
        if self.hub is not None:
            from zettelkasten_memory.adapters.smcp_hub import GRANTABLE, HUB_TOOL_SPECS

            for name in GRANTABLE:
                capabilities[name]["parameters"] = {
                    **capabilities[name]["parameters"],
                    "task_id": {"type": "string", "description": (
                        "a task delegated to you that grants this tool: the call then works on "
                        "the delegator's memory")},
                }
            for name, spec in HUB_TOOL_SPECS.items():
                capabilities[name] = {"name": name, "description": spec["description"],
                                      "parameters": spec["parameters"], "auth_required": True}
        return self._reply("capability_discovery", {"capabilities": capabilities})

    def _hub_invoke(self, message: dict[str, Any], claims: dict[str, Any], tool_name: str,
                    parameters: dict[str, Any], namespace: str, conn: dict | None) -> Any:
        """An ``agent_*`` tool. The agent is the authenticated one; a trusted front end (a
        delegate key) may say which of its agents a call is for (``as_agent``)."""
        from zettelkasten_memory.adapters.smcp_hub import HUB_TOOL_SPECS, MAX_WAIT, HubError
        from zettelkasten_memory.storelock import StoreLockedError

        if self.hub is None:
            return self._error(message["id"], f"Tool '{tool_name}' not found (no agent hub on this node)")
        if tool_name not in HUB_TOOL_SPECS:
            return self._error(message["id"], f"Tool '{tool_name}' not found")
        try:
            agent = self._acting_agent(claims, parameters)
        except ValueError as exc:
            return self._error(message["id"], f"Tool execution failed: {exc}")
        named_ns = parameters.pop("namespace", None)
        if named_ns is not None and claims.get("dlg"):
            # a front end's call is for the memory it names (what a delegated task may lend)
            if not isinstance(named_ns, str) or not _NAMESPACE_RE.fullmatch(named_ns):
                return self._error(message["id"], "Tool execution failed: bad namespace")
            namespace = named_ns
        try:
            result = self.hub.call(agent, tool_name, parameters, namespace=namespace,
                                   admin=bool(claims.get("adm")))
        except (HubError, PermissionError, TypeError) as exc:
            return self._error(message["id"], f"Tool execution failed: {exc}")
        except StoreLockedError:
            return self._error(message["id"], "Tool execution failed: the hub is busy, try again")
        if tool_name == "agent_inbox" and not result["messages"] and conn is not None:
            try:
                wait = min(float(parameters.get("wait") or 0), MAX_WAIT)
            except (TypeError, ValueError):
                wait = 0.0
            if wait > 0:
                # nothing yet: the connection waits for mail, then asks once more without waiting
                original = dict(message["payload"].get("parameters") or {})
                retry = {**message, "payload": {**message["payload"],
                                                "parameters": {**original, "wait": 0}}}
                kind = parameters.get("kind") if isinstance(parameters.get("kind"), str) else None
                return _Wait(f"mail:{agent}", wait,
                             lambda: self.hub.has_mail(agent, kind),
                             lambda: self._handle_message(retry, conn=conn))
        return self._reply("tool_response", {"tool_name": tool_name, "result": result, "status": "success"})

    def _handle_tool_invoke(self, message: dict[str, Any], fed=None, conn=None) -> dict[str, Any]:
        payload = message.get("payload") or {}
        claims = self._authorize(payload, "tool_invoke")
        if claims is None:
            return self._error(message["id"], "Unauthorized")
        namespace = claims["ns"]

        tool_name = payload.get("tool_name")

        # A2A federation verbs (invoked as tool_invoke per the SMCP A2A spec),
        # handled before normal tool dispatch when federation is enabled. The
        # session token still gates access; the forwarding proof + client token
        # provide the cross-node authorization.
        if tool_name == "federated_result_poll":
            return self._result_poll(message, dict(payload.get("parameters") or {}), fed)
        if tool_name == "federated_result":
            return self._result_push(message, dict(payload.get("parameters") or {}), fed)
        if tool_name in ("federated_key_exchange", "federated_forward"):
            if not self.config.federation_enabled or fed is None:
                return self._error(message["id"], "federation not enabled on this node")
            params = dict(payload.get("parameters") or {})
            try:
                if tool_name == "federated_key_exchange":
                    result = fed.key_exchange(params)
                else:
                    result = fed.forward(params)
            except Exception as exc:  # noqa: BLE001 - report federation failures over the wire
                return self._error(message["id"], f"federation error: {exc}")
            if isinstance(result, _Wait):   # a forwarded task that waits for a change
                inner = result

                def reply() -> dict[str, Any]:
                    try:
                        out = inner.then()
                    except Exception as exc:  # noqa: BLE001
                        return self._error(message["id"], f"federation error: {exc}")
                    return self._reply("tool_response", {"tool_name": tool_name, "result": out,
                                                         "status": "success"})

                return _Wait(inner.key, inner.timeout, inner.ready, reply)
            return self._reply("tool_response", {"tool_name": tool_name, "result": result, "status": "success"})

        parameters = dict(payload.get("parameters") or {})

        if self.hub is not None:
            self.hub.seen(self._agent_of(claims))
        if isinstance(tool_name, str) and tool_name.startswith("agent_"):
            return self._hub_invoke(message, claims, tool_name, parameters, namespace, conn)

        # A memory call made for a delegated task works on the memory that task grants.
        task_id = parameters.pop("task_id", None)
        try:
            acting = self._acting_agent(claims, parameters)
        except ValueError as exc:
            return self._error(message["id"], f"Tool execution failed: {exc}")
        if "namespace" in parameters:
            named = parameters.pop("namespace")
            if claims.get("dlg"):
                # A trusted front end says whose memory this call is for.
                if not isinstance(named, str) or not _NAMESPACE_RE.fullmatch(named):
                    return self._error(message["id"], "Tool execution failed: bad namespace")
                namespace = named
            else:
                logger.warning(
                    "client-supplied namespace ignored; connection is bound to %r", namespace
                )

        # Who wrote a memory: only a trusted front end, which knows whose call this
        # is, may say so. From anybody else it is dropped, like a namespace.
        author = parameters.pop("author", None)
        if not claims.get("dlg") or not (isinstance(author, str) and _NAMESPACE_RE.fullmatch(author)):
            author = None

        if tool_name not in _tools.TOOL_SPECS:
            return self._error(message["id"], f"Tool '{tool_name}' not found")

        granted = ""
        if task_id is not None:
            if self.hub is None:
                return self._error(message["id"], "Tool execution failed: no agent hub on this node "
                                                  "(task_id is for tasks delegated through it)")
            from zettelkasten_memory.adapters.smcp_hub import HubError

            try:
                namespace = self.hub.grant_namespace(acting, task_id, tool_name)
            except HubError as exc:
                return self._error(message["id"], f"Tool execution failed: {exc}")
            author, granted = None, f"{acting} for {task_id}"

        if (
            (namespace in self.config.protected_namespaces or self._is_document(namespace))
            and not claims.get("adm")
            and _deletes(tool_name, parameters)
        ):
            return self._error(
                message["id"],
                "Tool execution failed: this memory is shared by the whole team; only the "
                "account's admins can delete from it",
            )

        try:
            # one call at a time against the store file: re-read it if another
            # process wrote it, save on the way out if this call changed it
            with _tools.session(self.memory, self.persist_path, self.encrypt):
                # who is writing, as authenticated: the key, and the person a
                # trusted front end says it acts for. Never the client's word.
                kid = str(claims.get("kid") or f"ns:{claims['ns']}")
                writer = f"{granted or author} via {kid}" if (granted or author) else kid
                result = self._dispatch(tool_name, parameters, namespace, author, writer)
        except (ValueError, KeyError, TypeError) as exc:
            return self._error(message["id"], f"Tool execution failed: {exc}")
        except (StoreLockedError, StoreConflictError) as exc:
            logger.warning("store busy or changed underneath: %s", exc)
            return self._error(message["id"], "Tool execution failed: the store is busy, try again")

        return self._reply(
            "tool_response",
            {"tool_name": tool_name, "result": result, "status": "success"},
        )

    def _result_poll(self, message: dict[str, Any], params: dict[str, Any], fed) -> Any:
        """``federated_result_poll`` (A2A §9): the signed results of a task a peer forwarded
        here with a reply ticket, for that peer only; waits up to ``wait`` for a new one."""
        from zettelkasten_memory.adapters.smcp_hub import HubError

        if not self.config.federation_enabled or fed is None or self.hub is None:
            return self._error(message["id"], "federation results are not served on this node")
        try:
            from_node, ticket, after, wait = fed.open_poll(params)
            got = self.hub.result_poll(ticket, after, from_node)
        except (ValueError, HubError) as exc:
            return self._error(message["id"], f"federation error: {exc}")

        def reply(current: dict[str, Any] | None = None) -> dict[str, Any]:
            try:
                now = current or self.hub.result_poll(ticket, after, from_node)
                sealed = fed.seal(from_node, {"results": now["results"], "more": False})
            except (ValueError, HubError, KeyError) as exc:
                return self._error(message["id"], f"federation error: {exc}")
            return self._reply("tool_response", {"tool_name": "federated_result_poll",
                                                 "result": sealed, "status": "success"})

        if got["results"] or got["final"] or wait <= 0:
            return reply(got)
        return _Wait(f"task:{got['task_id']}", wait,
                     lambda: self.hub.has_results(ticket, after), reply)

    def _result_push(self, message: dict[str, Any], params: dict[str, Any], fed) -> dict[str, Any]:
        """``federated_result`` (A2A §9.4): results a worker pushes back for a task this node
        forwarded to it with a reply ticket that allows push. Each is checked as §9.3 says
        (this node's ticket, from that worker, for that task, signed by it, next in line); the
        answer is the highest seq accepted, which acknowledges up to it."""
        inbox = self.federation_results
        if not self.config.federation_enabled or fed is None or inbox is None:
            return self._error(message["id"], "federation results are not taken on this node")
        try:
            from_node, results = fed.open_push(params)
            ticket = (results[0].get("result") or {}).get("ticket") \
                if isinstance(results[0], dict) else None
            record = inbox.tickets.get(ticket)
            if record is not None and "push" not in record["modes"]:
                raise ValueError("this ticket takes results by poll only")
            before = inbox.after(ticket) if ticket else 0
            accepted = inbox.accept_push(results, from_node)
            sealed = fed.seal(from_node, {"accepted": accepted})
        except ValueError as exc:
            return self._error(message["id"], f"federation error: {exc}")
        if accepted and accepted > before:
            self._wake(f"result:{ticket}")
            if self.hub is not None:
                self.hub.audit.record("federated_result", agent=f"node:{from_node}",
                                      ticket=ticket[:12], seq=accepted,
                                      final=inbox.tickets[ticket]["final"])
        return self._reply("tool_response", {"tool_name": "federated_result",
                                             "result": sealed, "status": "success"})

    def _is_document(self, namespace: str) -> bool:
        """Whether `namespace` is a document namespace (matches a configured prefix)."""
        return any(namespace.startswith(p) for p in self.config.document_namespaces)

    def _cap_of(self, namespace: str) -> dict[str, Any]:
        """How many memories this namespace may hold and what happens at the cap, for a
        viewer: {cap: 0 when there is none, when_full: "refuse" | "forget"}."""
        if namespace in self.config.protected_namespaces:
            return {"cap": self.config.protected_cap, "when_full": "refuse"}
        if self._is_document(namespace):
            return {"cap": self.config.document_cap, "when_full": "refuse"}
        return {"cap": self.config.namespace_cap, "when_full": "forget"}

    def _dispatch(
        self,
        tool_name: str,
        params: dict[str, Any],
        namespace: str,
        author: str | None = None,
        writer: str = "",
    ) -> Any:
        mem = self.memory
        if tool_name == "memory_store":
            # `author` in the metadata is never the caller's to write: only the
            # front end's word for it is kept.
            metadata = dict(params.get("metadata") or {})
            metadata.pop("author", None)
            if author:
                metadata["author"] = author
            protected = namespace in self.config.protected_namespaces
            document = self._is_document(namespace)
            if protected:
                # what everybody reads takes no personal data; a person's own memory may
                text = " ".join(
                    [str(params.get("content") or ""), str(params.get("search_text") or ""),
                     str(params.get("source") or ""), str(params.get("source_text") or ""),
                     " ".join(str(t) for t in (params.get("tags") or [])),
                     json.dumps(metadata, default=str)]
                )
                found = detect_pii(text)
                if found:
                    raise ValueError(
                        "this memory is shared by the whole team and takes no personal data "
                        f"({', '.join(k.replace('_', ' ') for k in found)} found); leave it out, "
                        "or store it in your own memory"
                    )
                cap = self.config.protected_cap
                if cap and mem.namespace_stats(namespace)["total_zettels"] >= cap:
                    raise ValueError(
                        f"the team's memory is full ({cap:,} memories); nothing was stored. "
                        "Tell the user: the account's admins can delete what is out of date"
                    )
            elif document:
                # Indexed documents take personal data (the gateway masks it before any model
                # sees it) but never forget: at the cap a store is refused, nothing is dropped.
                cap = self.config.document_cap
                if cap and mem.namespace_stats(namespace)["total_zettels"] >= cap:
                    raise ValueError(
                        f"this document space is full ({cap:,} chunks); nothing was stored. "
                        "Tell the user: delete some documents to make room"
                    )
            result = _tools.store(
                mem,
                str(params["content"]),
                params.get("tags"),
                float(params.get("importance", 0.5)),
                metadata,
                str(params.get("content_type", "text")),
                params.get("search_text"),
                params.get("supersedes"),
                params.get("valid_from"),
                params.get("valid_until"),
                params.get("source"),
                params.get("source_text"),
                params.get("trust"),
                namespace=namespace,
                recorded_by=writer,
            )
            if not protected and not document and self.config.namespace_cap:
                gone = mem.evict_namespace(namespace, self.config.namespace_cap)
                if gone:
                    result["forgotten"] = gone
            self._persist()
            return result
        if tool_name in ("memory_search", "memory_get", "memory_connections", "memory_reflect"):
            self._reads_dirty = True
        if tool_name == "memory_history":
            return _tools.history(mem, str(params["memory_id"]), namespace=namespace)
        if tool_name == "memory_search":
            return _tools.search(
                mem,
                str(params["query"]),
                int(params.get("limit", 5)),
                params.get("content_type"),
                params.get("as_of"),
                bool(params.get("include_history", False)),
                params.get("trust"),
                namespace=namespace,
            )
        if tool_name == "memory_get":
            return _tools.get(mem, str(params["memory_id"]), namespace=namespace)
        if tool_name == "memory_delete":
            result = _tools.delete(mem, str(params["memory_id"]), namespace=namespace)
            self._persist()
            return result
        if tool_name == "memory_connections":
            return _tools.connections(
                mem, str(params["memory_id"]), int(params.get("depth", 1)), namespace=namespace
            )
        if tool_name == "memory_stats":
            return {**_tools.stats(mem, namespace=namespace), **self._cap_of(namespace)}
        if tool_name == "memory_clear":
            result = _tools.clear(mem, bool(params.get("confirm", False)), namespace=namespace)
            if result.get("deleted"):
                self._persist()
            return result
        if tool_name == "memory_graph":
            return {**_tools.graph(
                mem,
                int(params.get("max_nodes", 200)),
                int(params.get("top", 10)),
                namespace=namespace,
            ), **self._cap_of(namespace)}
        if tool_name == "memory_reflect":
            return _tools.reflect(
                mem, str(params["topic"]), int(params.get("limit", 10)), namespace=namespace
            )
        if tool_name == "memory_prune":
            result = _tools.prune(
                mem,
                params.get("max_age_days"),
                params.get("min_importance"),
                int(params.get("limit", 20)),
                bool(params.get("dry_run", True)),
                namespace=namespace,
            )
            if result.get("removed"):
                self._persist()
            return result
        if tool_name == "memory_erase":
            result = _tools.erase(
                mem,
                params.get("written_by"),
                params.get("contains"),
                params.get("tags"),
                bool(params.get("dry_run", True)),
                namespace=namespace,
            )
            if result.get("deleted"):
                self._persist()
            return result
        raise KeyError(tool_name)

    def _persist(self) -> None:
        _tools.persist_memory(self.memory, self.persist_path, encrypt=self.encrypt)
        self._reads_dirty = False

    def flush_reads(self) -> bool:
        """Save access metadata changed by reads since the last save. True if it saved."""
        if not self._reads_dirty or not self.persist_path:
            return False
        with _tools.session(self.memory, self.persist_path, self.encrypt):
            self._persist()
        return True

    async def _flush_loop(self) -> None:
        while True:
            await asyncio.sleep(self.read_flush_secs)
            try:
                self.flush_reads()
                if self.hub is not None:
                    self.hub.expire()   # overdue tasks expire (and tell their delegators) unasked
                    self.hub.flush()    # this process is alive (presence); when agents were seen
            except Exception:  # noqa: BLE001 - a failed background save is retried next round
                logger.exception("saving access metadata failed")

    async def _watch_loop(self, every: float = 0.5) -> None:
        """While calls wait, notice what other server processes sharing the hub wrote
        (new mail, changed tasks) and wake them."""
        while True:
            await asyncio.sleep(every)
            if self.hub is None or not self._waiters:
                continue
            try:
                self.hub.poll()
            except Exception:  # noqa: BLE001 - retried next round
                logger.exception("reading the hub's journal failed")

    def _handle_message(self, message: dict[str, Any], fed=None, conn=None) -> Any:
        """The reply to one message; ``_Wait`` when the call should wait first (only from a
        live connection: ``conn`` for an inbox, ``fed`` for a forwarded task)."""
        msg_type = message.get("type")
        if msg_type == "handshake":
            return self._handle_handshake(message)
        if msg_type == "auth":
            return self._handle_auth(message, conn)
        if msg_type == "capability_discovery":
            return self._handle_discovery(message)
        if msg_type == "tool_invoke":
            return self._handle_tool_invoke(message, fed=fed, conn=conn)
        if msg_type == "heartbeat":
            return self._reply("heartbeat", {"status": "alive", "timestamp": time.time()})
        return self._error(str(message.get("id", "")), "Unknown message type")

    # -- transport ---------------------------------------------------------

    async def _connection(self, websocket) -> None:
        import json as _json

        import websockets

        peer = getattr(websocket, "remote_address", None)
        logger.info("connection from %s", peer)
        # One replay guard per connection: a signed, still-fresh envelope may
        # not be re-submitted.  Sized to the freshness window so memory stays
        # bounded.  Only meaningful when freshness checking is on.
        replay_guard = ReplayGuard(ttl=self.config.max_skew) if self.config.max_skew else None
        # Per-connection federation state (ECDH sessions + proof-nonce cache).
        fed = self._new_fed_receiver() if self.config.federation_enabled else None
        session = None          # SMCP 4.0, once the client asked for it
        v4 = self._v4
        conn: dict[str, Any] = {}   # per-connection: the authenticated agent (hub presence)
        send_lock = asyncio.Lock()  # one frame at a time, sealed in the order it is sent
        waiting: set[asyncio.Task] = set()

        def once(fn, plain: bool, key: str | None, rid: str) -> Any:
            self._plain, self._conn_key, self._rid = plain, key, rid
            try:
                return fn()
            finally:
                self._plain, self._conn_key, self._rid = False, None, ""

        async def send(out: dict[str, Any], sealed: bool) -> None:
            async with send_lock:
                frame = session.wrap(out["type"], out["payload"]) if sealed else out
                await websocket.send(_json.dumps(frame))

        async def answer_later(wait: _Wait, rid: str, key: str | None) -> None:
            try:
                await self._finish_wait(wait)
                out = once(wait.then, True, key, rid)
            except Exception as exc:  # noqa: BLE001
                logger.warning("error finishing a waiting call from %s: %s", peer, exc)
                out = {"type": "error", "payload": {"request_id": rid, "error": "internal error"}}
            try:
                await send(out, True)
            except websockets.ConnectionClosed:
                pass

        try:
            async for raw in websocket:
                if session is not None:
                    try:
                        rid, mtype, inner = session.unwrap(_json.loads(raw))
                        inner = session.verify_client(inner, require=self.config.require_client_key)
                    except (v4.V4Error, ValueError, TypeError) as exc:
                        logger.warning("refused SMCP 4.0 message from %s: %s", peer, exc)
                        async with send_lock:
                            await websocket.send(_json.dumps(v4.plain_envelope("error", {"error": str(exc)})))
                        await websocket.close(code=1008, reason="SMCP 4.0 message refused")
                        return
                    if mtype == "handshake":
                        out = {"type": "error", "payload": {"request_id": rid, "error": "Handshake already complete"}}
                    else:
                        msg = {"id": rid, "type": mtype, "payload": inner}
                        try:
                            out = once(lambda: self._handle_message(msg, fed=fed, conn=conn),
                                       True, session.client_key, rid)
                        except Exception as exc:  # never let one bad frame kill the task
                            logger.warning("error handling message from %s: %s", peer, exc)
                            out = {"type": "error", "payload": {"request_id": rid, "error": "internal error"}}
                        if isinstance(out, _Wait):
                            if len(waiting) < MAX_WAITS_PER_CONNECTION:
                                # answered when ready; the next requests go on meanwhile
                                task = asyncio.ensure_future(answer_later(out, rid, session.client_key))
                                waiting.add(task)
                                task.add_done_callback(waiting.discard)
                                continue
                            out = once(out.then, True, session.client_key, rid)
                    await send(out, True)
                    continue
                try:
                    first = _json.loads(raw)
                except (ValueError, TypeError):
                    first = None
                if v4.is_v4_hello(first):
                    if self.identity is None:
                        await websocket.send(_json.dumps(v4.plain_envelope("error", {"error": "This node does not speak SMCP 4.0"})))
                        continue
                    try:
                        answer, session = v4.server_answer(self.identity, self.config.node_id, first.get("payload"))
                    except v4.V4Error as exc:
                        await websocket.send(_json.dumps(v4.plain_envelope("error", {"error": f"Handshake refused: {exc}"})))
                        continue
                    answer["request_id"] = str(first.get("id") or "")
                    await websocket.send(_json.dumps(v4.plain_envelope("handshake", answer)))
                    continue
                if self.config.v4_only:
                    await websocket.send(_json.dumps(v4.plain_envelope("error", {"error": "This node requires SMCP 4.0"})))
                    await websocket.close(code=1008, reason="SMCP 4.0 required")
                    return
                try:
                    message = parse_message(
                        self.crypto,
                        raw,
                        max_skew=self.config.max_skew,
                        replay_guard=replay_guard,
                    )
                    response = once(lambda: self._handle_message(message, fed=fed, conn=conn),
                                    False, None, "")
                    if isinstance(response, _Wait):
                        # version 3 clients expect answers in order: this one waits in line
                        await self._finish_wait(response)
                        response = once(response.then, False, None, "")
                except SMCPProtocolError as exc:
                    logger.warning("rejected message from %s: %s", peer, exc)
                    await websocket.send(_json.dumps(self._error("", str(exc))))
                    continue
                except Exception as exc:  # never let one bad frame kill the task
                    logger.warning("error handling message from %s: %s", peer, exc)
                    await websocket.send(_json.dumps(self._error("", "internal error")))
                    continue
                await websocket.send(_json.dumps(response))
        except websockets.ConnectionClosed:
            logger.info("connection closed: %s", peer)
        finally:
            for task in list(waiting):
                task.cancel()
            if self.hub is not None and conn.get("agent"):
                self.hub.disconnected(conn["agent"])

    def health(self) -> dict[str, Any]:
        """What ``GET /healthz`` answers: enough for a load balancer, a container
        health check or a tunnel watchdog, nothing about the memories."""
        from zettelkasten_memory import __version__

        versions = ["4.0"] if self.config.v4_only else (
            [PROTOCOL_VERSION, "4.0"] if self.identity is not None else [PROTOCOL_VERSION])
        return {"status": "ok", "node_id": self.config.node_id, "smcp": versions,
                "version": __version__}

    def _process_request(self, connection, request):
        """Plain HTTP on the WebSocket port: ``/healthz`` answers, every other
        path goes on to the WebSocket handshake."""
        if request.path.split("?", 1)[0] in ("/healthz", "/health"):
            response = connection.respond(200, json.dumps(self.health()) + "\n")
            del response.headers["Content-Type"]  # assignment would add a second one
            response.headers["Content-Type"] = "application/json"
            response.headers["Cache-Control"] = "no-store"
            return response
        return None

    async def serve(self) -> None:
        from websockets.asyncio.server import serve

        extra = {"reuse_port": True} if self.config.reuse_port else {}
        async with serve(
            self._connection,
            self.config.host,
            self.config.port,
            max_size=self.config.max_message_bytes,
            ping_interval=20,
            ping_timeout=10,
            process_request=self._process_request,
            **extra,
        ):
            logger.info(
                "SMCP memory server %r listening on ws://%s:%d (%d api key(s); GET /healthz)",
                self.config.node_id,
                self.config.host,
                self.config.port,
                len(self.config.api_keys),
            )
            if self.identity is not None:
                logger.info("SMCP 4.0%s; server key %s", " only" if self.config.v4_only else " + 3",
                            self._v4.public_hex(self.identity))
            # Run until asked to stop (SIGTERM/SIGINT), then save what reads changed.
            loop = asyncio.get_running_loop()
            stop: asyncio.Future = loop.create_future()
            import signal

            for sig in (signal.SIGTERM, signal.SIGINT):
                try:
                    loop.add_signal_handler(sig, lambda: stop.done() or stop.set_result(None))
                except (NotImplementedError, RuntimeError):  # pragma: no cover - e.g. Windows
                    pass
            flusher = asyncio.ensure_future(self._flush_loop())
            watcher = asyncio.ensure_future(self._watch_loop())
            try:
                await stop
            finally:
                flusher.cancel()
                watcher.cancel()
                self.flush_reads()
                if self.hub is not None:
                    self.hub.close()
                    self.hub.audit.close()


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Zettelkasten Memory SMCP Server (secrets via env vars only)",
    )
    parser.add_argument("--host", type=str, default=None, help="Bind host (default 127.0.0.1)")
    parser.add_argument("--port", type=int, default=None, help="Bind port (default 8765)")
    parser.add_argument("--persist", type=str, default=None, help="Path to store file")
    parser.add_argument("--name", type=str, default=None, help="Node id (default zettel-memory)")
    parser.add_argument("--provider", type=str, default=None, help="Embedding provider")
    parser.add_argument("--model", type=str, default=None, help="Embedding model")
    parser.add_argument("--account", type=str, default=None, help="Snowflake account identifier")
    parser.add_argument("--base-url", type=str, default=None, help="Base URL for ollama/malgra")
    parser.add_argument("--compress", action="store_true", default=False)
    parser.add_argument(
        "--backend",
        type=str,
        default="hybrid",
        choices=["embedding", "hybrid", "faiss"],
        help="Index type for provider embeddings: hybrid (default)|embedding|faiss",
    )
    parser.add_argument("--rerank", type=str, default=None,
                        help="cross-encoder|cohere|jina|voyage|llamacpp|none (default none)")
    parser.add_argument("--rerank-model", type=str, default=None)
    parser.add_argument("--rerank-url", type=str, default=None)
    parser.add_argument("--rerank-depth", type=int, default=None)
    parser.add_argument("--faiss-index", type=str, default="flat", choices=["flat", "hnsw"])
    parser.add_argument(
        "--encrypt",
        action="store_true",
        default=False,
        help="Require AES-256-GCM at rest (ZETTEL_MEMORY_* env vars)",
    )
    parser.add_argument(
        "--camouflage",
        action="store_true",
        default=False,
        help="Tokenize PII before indexing/persisting (ZETTEL_PII_KEY env var)",
    )
    parser.add_argument("--no-detokenize", action="store_true", default=False)
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")

    config = SMCPServerConfig.from_env()
    if args.host:
        config.host = args.host
    if args.port:
        config.port = args.port
    if args.name:
        config.node_id = args.name

    encrypt: bool | str = "auto"
    if args.encrypt:
        from zettelkasten_memory import crypto

        if not crypto.encryption_available():
            raise SystemExit(
                "--encrypt requires key material: set ZETTEL_MEMORY_KEY, "
                "ZETTEL_MEMORY_KEY_FILE, or ZETTEL_MEMORY_PASSPHRASE"
            )
        encrypt = True

    camouflage = None
    if args.camouflage:
        from zettelkasten_memory.camouflage import CamouflageCodec, CamouflageError

        try:
            camouflage = CamouflageCodec(reveal=not args.no_detokenize)
        except CamouflageError as exc:
            raise SystemExit(str(exc))

    backend = _tools.build_backend(
        provider=args.provider,
        model=args.model,
        account=args.account,
        base_url=args.base_url,
        compression=args.compress,
        backend_type=args.backend,
        faiss_index=args.faiss_index,
    )
    try:
        reranker = _tools.build_reranker(args.rerank, args.rerank_model, args.rerank_url)
    except (ImportError, ValueError) as exc:
        raise SystemExit(str(exc))
    memory = _tools.build_memory(
        args.persist, backend, camouflage=camouflage, reranker=reranker,
        rerank_depth=args.rerank_depth,
    )
    server = ZettelSMCPServer(memory, config, args.persist, encrypt=encrypt)
    asyncio.run(server.serve())


if __name__ == "__main__":
    main()
