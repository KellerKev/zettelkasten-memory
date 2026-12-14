"""SMCP 4.0 client: reach a memory server (or any SMCP 4.0 node) from Python,
a shell, or an MCP agent.

The connection is end-to-end: the server proves its Ed25519 key, which the
client pins, and every message is encrypted with keys made for the session.
A relay in between (a TLS proxy, an SSH jump host, a rixi gateway) carries
ciphertext and cannot impersonate the server. See docs/deployment.md.

Python::

    from zettelkasten_memory.adapters.smcp_client import SMCPClient

    async with SMCPClient("wss://memory.example.org", api_key=KEY,
                          server_key="<server public key, 64 hex>",
                          identity="~/.config/zettel/agent.key") as mem:
        await mem.call("memory_store", content="the deploy window is Friday")
        hits = await mem.call("memory_search", query="deploy window")

    # synchronous code:
    from zettelkasten_memory.adapters.smcp_client import connect_sync
    with connect_sync("wss://...", api_key=KEY, server_key="...") as mem:
        mem.call("memory_search", query="deploy window")

Shell (settings from the environment, see ``ENV`` below)::

    python -m zettelkasten_memory.adapters.smcp_client keygen ~/.config/zettel/agent.key
    python -m zettelkasten_memory.adapters.smcp_client pubkey /var/lib/zettel/server.key
    python -m zettelkasten_memory.adapters.smcp_client tools
    python -m zettelkasten_memory.adapters.smcp_client call memory_search query="deploy window"
    python -m zettelkasten_memory.adapters.smcp_client mcp     # stdio MCP server -> the remote node

``mcp`` lets any MCP agent (Claude Code, an MCP gateway) use a central memory
server: it lists the remote tools and forwards every call.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import os
import ssl
import sys
import threading
import time
from pathlib import Path
from typing import Any, Iterable

from zettelkasten_memory.adapters import smcp_v4 as v4

ENV = {
    "url": "ZETTEL_SMCP_URL",  # ws://host:port or wss://host
    "api_key": "ZETTEL_SMCP_API_KEY",
    "server_key": "ZETTEL_SMCP_SERVER_KEY",  # pinned server public key(s), comma-separated hex
    "known_keys": "ZETTEL_SMCP_KNOWN_KEYS",  # trust-on-first-use file, if no pin is given
    "identity": "ZETTEL_SMCP_CLIENT_KEY_FILE",  # this client's Ed25519 key file
    "client_id": "ZETTEL_SMCP_CLIENT_ID",
    "ca_file": "ZETTEL_SMCP_CA_FILE",  # CA bundle for wss:// to a private CA
}

logger = logging.getLogger(__name__)

#: re-authenticate this long before the session token expires
TOKEN_MARGIN = 60.0


class SMCPError(Exception):
    """The server refused a request, or the session could not be set up."""


def _pins(server_key: str | Iterable[str] | None) -> list[str]:
    if not server_key:
        return []
    items = server_key.split(",") if isinstance(server_key, str) else list(server_key)
    pins = [k.strip().lower() for k in items if k and k.strip()]
    for k in pins:
        if len(k) != 64 or any(c not in "0123456789abcdef" for c in k):
            raise ValueError("a server key is 32 bytes in hex (64 characters)")
    return pins


def _load_identity(identity):
    if identity is None or identity == "":
        return None
    if isinstance(identity, (str, Path)):
        path = os.path.expanduser(str(identity))
        if not os.path.exists(path):
            raise FileNotFoundError(f"client key file {path} not found (make one with: keygen)")
        return v4.load_or_create_identity(path)
    return identity  # an Ed25519PrivateKey


class KnownKeys:
    """Trust on first use, like SSH's known_hosts: the first key a server shows
    for a URL is recorded; a different key later is refused."""

    def __init__(self, path: str | Path):
        self.path = Path(os.path.expanduser(str(path)))

    def _read(self) -> dict[str, str]:
        if not self.path.exists():
            return {}
        out = {}
        for line in self.path.read_text().splitlines():
            parts = line.split()
            if len(parts) == 2 and not line.startswith("#"):
                out[parts[0]] = parts[1].lower()
        return out

    def check(self, url: str, key: str) -> None:
        known = self._read().get(url)
        if known is None:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with open(self.path, "a", encoding="utf-8") as f:
                f.write(f"{url} {key}\n")
            os.chmod(self.path, 0o600)
            # the spec asks that the user be told what was pinned (SMCP §10.1)
            logger.warning(
                "trust on first use: recorded server key %s for %s in %s; compare it with "
                "the key the server logs (pubkey on its key file)",
                key,
                url,
                self.path,
            )
        elif known != key:
            raise SMCPError(
                f"the server at {url} shows key {key}, but {known} is recorded in "
                f"{self.path}: possible man in the middle (remove the line if the "
                f"server's key really changed)"
            )


def _ssl_context(url: str, ca_file: str | None):
    if not url.startswith("wss://"):
        return None
    ctx = ssl.create_default_context(cafile=os.path.expanduser(ca_file) if ca_file else None)
    return ctx


def json_schema(params: dict[str, Any]) -> dict[str, Any]:
    """An SMCP capability's parameter map as JSON Schema (for MCP)."""
    props: dict[str, Any] = {}
    required = []
    for name, spec in (params or {}).items():
        spec = dict(spec or {})
        prop: dict[str, Any] = {}
        for k in ("type", "description", "default", "enum"):
            if k in spec:
                prop[k] = spec[k]
        if "items" in spec:
            items = spec["items"]
            prop["items"] = {"type": items} if isinstance(items, str) else items
        if prop.get("type") == "object" and "properties" not in prop:
            prop["additionalProperties"] = True
        props[name] = prop
        if spec.get("required"):
            required.append(name)
    schema: dict[str, Any] = {"type": "object", "properties": props}
    if required:
        schema["required"] = required
    return schema


class SMCPClient:
    """One SMCP 4.0 session to one node. Several requests may be in flight at once
    (an inbox waiting for mail does not hold up a search): each answer names the
    request it answers, and one reader hands it to whoever waits for it. The
    session token is renewed before it expires, and a dropped connection is
    re-opened before the next request (a request already sent is never repeated)."""

    def __init__(
        self,
        url: str,
        api_key: str,
        *,
        server_key: str | Iterable[str] | None = None,
        known_keys: str | Path | None = None,
        identity=None,
        client_id: str | None = None,
        ca_file: str | None = None,
        timeout: float = 30.0,
        max_message_bytes: int = 1_048_576,
    ) -> None:
        if not url.startswith(("ws://", "wss://")):
            raise ValueError("url must start with ws:// or wss://")
        self.url = url.rstrip("/")
        self.api_key = api_key
        self.pins = _pins(server_key)
        self.known = KnownKeys(known_keys) if known_keys and not self.pins else None
        if not self.pins and self.known is None:
            raise ValueError(
                "pin the server's key (server_key=..., from `pubkey` on the server's key file) "
                "or give known_keys= for trust on first use"
            )
        self.identity = _load_identity(identity)
        self.client_id = client_id or os.environ.get(ENV["client_id"]) or "zettel-client"
        self.ca_file = ca_file
        self.timeout = timeout
        self.max_message_bytes = max_message_bytes
        self._ws = None
        self._session: v4.Session | None = None
        self._proof: dict[str, str] = {}
        self._token: str | None = None
        self._token_expires = 0.0
        self._lock = asyncio.Lock()  # (re)connecting and authenticating
        self._send_lock = asyncio.Lock()  # frames are sealed in the order they are sent
        self._pending: dict[str, asyncio.Future] = {}  # request id -> its answer, oldest first
        self._reader: asyncio.Task | None = None
        self.server_key: str | None = None
        self.node_id: str | None = None

    # -- connection ----------------------------------------------------------

    async def connect(self) -> "SMCPClient":
        from websockets.asyncio.client import connect

        self._ws = await connect(
            self.url,
            ssl=_ssl_context(self.url, self.ca_file),
            max_size=self.max_message_bytes,
            open_timeout=self.timeout,
            ping_interval=20,
            ping_timeout=20,
        )
        try:
            hs = v4.ClientHandshake(self.client_id, identity=self.identity)
            await self._ws.send(json.dumps(v4.plain_envelope("handshake", hs.hello())))
            reply = json.loads(await asyncio.wait_for(self._ws.recv(), self.timeout))
            if reply.get("type") != "handshake":
                raise SMCPError(str((reply.get("payload") or {}).get("error") or reply))
            try:
                session = hs.finish(reply["payload"], pinned_server_keys=self.pins or None)
            except v4.V4Error as exc:
                raise SMCPError(str(exc)) from exc
            if self.known is not None:
                self.known.check(self.url, session.server_key)
            self._session, self._proof = session, hs.proof(session)
            self.server_key, self.node_id = session.server_key, session.node_id
            self._token = None
            self._reader = asyncio.ensure_future(self._read(self._ws, session))
            await self._auth()
        except BaseException:
            await self.close()  # a half-open session is of no use to anyone
            raise
        return self

    async def close(self) -> None:
        ws, reader = self._ws, self._reader
        self._ws = self._session = None
        self._reader = None
        self._token = None
        if reader is not None and reader is not asyncio.current_task():
            reader.cancel()
        if ws is not None:
            await ws.close()
        self._fail_pending(SMCPError("the connection was closed"))

    async def __aenter__(self) -> "SMCPClient":
        return await self.connect()

    async def __aexit__(self, *exc) -> None:
        await self.close()

    def _open(self) -> bool:
        if self._ws is None or self._session is None:
            return False
        from websockets.protocol import State

        return self._ws.state is State.OPEN

    def _fail_pending(self, exc: Exception) -> None:
        pending, self._pending = self._pending, {}
        for fut in pending.values():
            if not fut.done():
                fut.set_exception(exc)

    async def _read(self, ws, session: v4.Session) -> None:
        """Hand each answer to the request it names (or, from a server that does not
        name it, to the oldest one: such a server answers in order)."""
        try:
            async for frame in ws:
                raw = json.loads(frame)
                if not raw.get("encrypted"):  # refused outside the session; it closes
                    raise SMCPError(str((raw.get("payload") or {}).get("error") or raw))
                try:
                    _rid, rtype, rpayload = session.unwrap(raw)
                except v4.V4Error as exc:
                    raise SMCPError(str(exc)) from exc
                rid = rpayload.get("request_id") if isinstance(rpayload, dict) else None
                fut = self._pending.pop(rid, None) if isinstance(rid, str) else None
                if fut is None and self._pending and not isinstance(rid, str):
                    fut = self._pending.pop(next(iter(self._pending)))
                if fut is not None and not fut.done():
                    fut.set_result((rtype, rpayload))
            raise SMCPError("the server closed the connection")
        except asyncio.CancelledError:
            raise
        except Exception as exc:  # noqa: BLE001 - every waiting request learns why
            error = exc if isinstance(exc, SMCPError) else SMCPError(f"connection lost: {exc}")
            if self._ws is ws:
                self._ws = self._session = None
                self._token = None
                try:
                    await ws.close()
                except Exception:  # noqa: BLE001
                    pass
            self._fail_pending(error)

    async def _request(
        self, msg_type: str, payload: dict[str, Any], extra_wait: float = 0.0
    ) -> dict[str, Any]:
        session, ws = self._session, self._ws
        if session is None or ws is None:
            raise SMCPError("not connected")
        loop = asyncio.get_running_loop()
        async with self._send_lock:
            payload = dict(payload)
            if session.send_seq == 0:
                payload.update(self._proof)  # the client key's proof rides on the first message
            envelope = session.wrap(msg_type, payload)
            rid = envelope["id"]
            fut = self._pending[rid] = loop.create_future()
            try:
                await ws.send(json.dumps(envelope))
            except Exception as exc:
                self._pending.pop(rid, None)
                raise SMCPError(f"could not send: {exc}") from exc
        try:
            rtype, rpayload = await asyncio.wait_for(fut, self.timeout + extra_wait)
        except asyncio.TimeoutError:
            raise SMCPError(f"no answer within {self.timeout + extra_wait:.0f}s") from None
        finally:
            self._pending.pop(rid, None)
        if rtype == "error":
            raise SMCPError(str(rpayload.get("error") or rpayload))
        return rpayload

    async def _auth(self) -> None:
        # the server takes the client id from the handshake (SMCP §10.4)
        reply = await self._request("auth", {"api_key": self.api_key})
        if reply.get("status") != "success" or not reply.get("token"):
            raise SMCPError(f"authentication failed: {reply}")
        self._token = reply["token"]
        self._token_expires = time.time() + float(reply.get("expires_in") or 3600)

    async def _ready(self) -> str:
        async with self._lock:
            if not self._open():
                await self.connect()
            elif not self._token or time.time() > self._token_expires - TOKEN_MARGIN:
                await self._auth()
            assert self._token is not None
            return self._token

    async def _authed(
        self, msg_type: str, payload: dict[str, Any], extra_wait: float = 0.0
    ) -> dict[str, Any]:
        token = await self._ready()
        try:
            return await self._request(msg_type, {**payload, "token": token}, extra_wait)
        except SMCPError as exc:
            if "Unauthorized" not in str(exc) or not self._open():
                raise
        async with self._lock:  # e.g. the server restarted with a new token secret
            if self._token == token and self._open():
                await self._auth()
            token = self._token
        if token is None:
            raise SMCPError("not connected")
        return await self._request(msg_type, {**payload, "token": token}, extra_wait)

    # -- requests ------------------------------------------------------------

    async def tools(self) -> dict[str, dict[str, Any]]:
        """The node's capabilities: name -> {description, parameters, ...}."""
        reply = await self._authed("capability_discovery", {})
        return dict(reply.get("capabilities") or {})

    async def call_tool(self, tool_name: str, parameters: dict[str, Any] | None = None) -> Any:
        parameters = dict(parameters or {})
        extra = 0.0
        if tool_name == "agent_inbox":  # the server may hold the reply until mail arrives
            try:
                extra = max(0.0, min(float(parameters.get("wait") or 0), 60.0))
            except (TypeError, ValueError):
                extra = 0.0
        reply = await self._authed(
            "tool_invoke", {"tool_name": tool_name, "parameters": parameters}, extra
        )
        if reply.get("status") not in (None, "success"):
            raise SMCPError(str(reply))
        return reply.get("result")

    async def call(self, tool_name: str, **parameters: Any) -> Any:
        return await self.call_tool(tool_name, parameters)

    async def ping(self) -> dict[str, Any]:
        await self._ready()
        return await self._request("heartbeat", {})


class SyncSMCPClient:
    """:class:`SMCPClient` for synchronous code: runs the session on its own
    event loop in a background thread."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        self._loop = asyncio.new_event_loop()
        self._thread = threading.Thread(target=self._loop.run_forever, daemon=True)
        self._thread.start()
        self.client = self._run(self._make(args, kwargs))

    async def _make(self, args, kwargs) -> SMCPClient:
        return SMCPClient(*args, **kwargs)  # its asyncio.Lock belongs to this loop

    def _run(self, coro):
        return asyncio.run_coroutine_threadsafe(coro, self._loop).result()

    def connect(self) -> "SyncSMCPClient":
        self._run(self.client.connect())
        return self

    def tools(self) -> dict[str, dict[str, Any]]:
        return self._run(self.client.tools())

    def call_tool(self, tool_name: str, parameters: dict[str, Any] | None = None) -> Any:
        return self._run(self.client.call_tool(tool_name, parameters))

    def call(self, tool_name: str, **parameters: Any) -> Any:
        return self.call_tool(tool_name, parameters)

    def close(self) -> None:
        if self._loop.is_running():
            self._run(self.client.close())
            self._loop.call_soon_threadsafe(self._loop.stop)
            self._thread.join(5)

    def __enter__(self) -> "SyncSMCPClient":
        return self

    def __exit__(self, *exc) -> None:
        self.close()


def connect_sync(*args: Any, **kwargs: Any) -> SyncSMCPClient:
    """Open a synchronous client (``with connect_sync(...) as mem: ...``)."""
    return SyncSMCPClient(*args, **kwargs).connect()


# ------------------------------------------------------------------
# MCP bridge: a local stdio MCP server whose tools are the remote node's
# ------------------------------------------------------------------


def build_mcp_bridge(client: SMCPClient, name: str = "zettel-remote"):
    """An MCP server (low-level API) that lists the remote node's tools and
    forwards each call over the SMCP session."""
    import mcp.types as types
    from mcp.server import Server

    from zettelkasten_memory import __version__

    async def list_tools(ctx, params) -> types.ListToolsResult:
        caps = await client.tools()
        return types.ListToolsResult(
            tools=[
                types.Tool(
                    name=tool,
                    description=spec.get("description", ""),
                    input_schema=json_schema(spec.get("parameters") or {}),
                )
                for tool, spec in sorted(caps.items())  # a stable order, as 2026-07-28 asks
                if not tool.startswith("federated_")  # node-to-node plumbing, not an agent's tool
            ]
        )

    async def call_tool(ctx, params: types.CallToolRequestParams) -> types.CallToolResult:
        # no input validation here: the remote node validates
        try:
            result = await client.call_tool(params.name, params.arguments or {})
        except SMCPError as exc:  # a tool error the agent sees, not a protocol error
            return types.CallToolResult(
                content=[types.TextContent(type="text", text=str(exc))], is_error=True
            )
        text = result if isinstance(result, str) else json.dumps(result, ensure_ascii=False)
        return types.CallToolResult(content=[types.TextContent(type="text", text=text)])

    return Server(name, version=__version__, on_list_tools=list_tools, on_call_tool=call_tool)


async def _serve_mcp(client: SMCPClient) -> None:
    from mcp.server.stdio import stdio_server

    server = build_mcp_bridge(client)
    await client.connect()
    try:
        async with stdio_server() as (read, write):
            await server.run(read, write, server.create_initialization_options())
    finally:
        await client.close()


# ------------------------------------------------------------------
# CLI
# ------------------------------------------------------------------


def _parse_value(text: str) -> Any:
    try:
        return json.loads(text)
    except ValueError:
        return text


def _client_from(args) -> SMCPClient:
    def get(name):
        return getattr(args, name) or os.environ.get(ENV[name])

    url, api_key = get("url"), os.environ.get(ENV["api_key"])
    if not url or not api_key:
        raise SystemExit(f"set {ENV['url']} and {ENV['api_key']} (the API key only from the env)")
    try:
        return SMCPClient(
            url,
            api_key,
            server_key=get("server_key"),
            known_keys=get("known_keys"),
            identity=get("identity"),
            client_id=get("client_id"),
            ca_file=get("ca_file"),
        )
    except (ValueError, FileNotFoundError) as exc:
        raise SystemExit(str(exc))


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        prog="python -m zettelkasten_memory.adapters.smcp_client",
        description="SMCP 4.0 client for a zettel memory server. Settings come from "
        + ", ".join(ENV.values())
        + " (flags override; the API key is read from the environment only).",
    )
    ap.add_argument("--url")
    ap.add_argument("--server-key", help="pinned server public key(s), hex, comma-separated")
    ap.add_argument("--known-keys", help="trust-on-first-use file (when no key is pinned)")
    ap.add_argument("--identity", help="this client's key file (Ed25519 seed, hex)")
    ap.add_argument("--client-id")
    ap.add_argument("--ca-file", help="CA bundle for wss:// to a private CA")
    sub = ap.add_subparsers(dest="cmd", required=True)
    kg = sub.add_parser("keygen", help="make a client key file; prints its public key")
    kg.add_argument("path")
    pk = sub.add_parser("pubkey", help="print the public key of a key file (to pin or register)")
    pk.add_argument("path")
    sub.add_parser("tools", help="list the node's tools")
    sub.add_parser("ping", help="connect, authenticate and send a heartbeat")
    cl = sub.add_parser("call", help="call a tool: call memory_search query=deploy limit=5")
    cl.add_argument("tool")
    cl.add_argument("params", nargs="*", help="key=value (values are JSON when they parse)")
    sub.add_parser("mcp", help="serve the node's tools as a local stdio MCP server")
    args = ap.parse_args(argv)

    if args.cmd == "keygen":
        path = os.path.expanduser(args.path)
        if os.path.exists(path):
            raise SystemExit(f"{path} exists; not overwriting it")
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        print(v4.public_hex(v4.load_or_create_identity(path)))
        return 0
    if args.cmd == "pubkey":
        with open(os.path.expanduser(args.path), encoding="utf-8") as f:
            print(v4.public_hex(v4.identity_from_hex(f.read())))
        return 0

    client = _client_from(args)
    if args.cmd == "mcp":
        asyncio.run(_serve_mcp(client))
        return 0

    async def run() -> Any:
        async with client:
            if args.cmd == "tools":
                return {
                    name: spec.get("description", "")
                    for name, spec in (await client.tools()).items()
                }
            if args.cmd == "ping":
                reply = await client.ping()
                return {"node_id": client.node_id, "server_key": client.server_key, **reply}
            params = {}
            for item in args.params:
                if "=" not in item:
                    raise SystemExit(f"parameters are key=value, got {item!r}")
                k, v = item.split("=", 1)
                params[k] = _parse_value(v)
            return await client.call_tool(args.tool, params)

    try:
        out = asyncio.run(run())
    except (SMCPError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    print(json.dumps(out, indent=2, ensure_ascii=False) if not isinstance(out, str) else out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
