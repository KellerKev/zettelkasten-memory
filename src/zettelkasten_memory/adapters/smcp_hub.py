"""The agent hub: agents that share one memory server find, message and hand work
to each other through it.

Served by the SMCP server as ``agent_*`` tools (``ZETTEL_SMCP_HUB=1``), so every
SMCP client, and every MCP client through the bridge, has them. The hub itself
has no transport: it is called with an agent id the server has already
authenticated, never one a client names.

* **Registry and presence.** ``agent_register`` describes an agent (what it
  does, its skills); ``agent_list`` shows who is there, online right now (an
  open authenticated connection) or when last seen.
* **Mailboxes.** ``agent_send`` / ``agent_inbox`` / ``agent_ack``. Messages are
  kept until acknowledged or expired (``ttl_seconds``, capped), survive a
  restart (encrypted with the store's key when it has one), and an inbox can
  wait for mail (long poll). An inbox that is full refuses new mail rather than
  dropping old.
* **Delegation.** ``agent_delegate`` hands a task to another agent, which
  answers with ``agent_task_update`` (accepted, running, done, failed,
  rejected); the delegator follows with ``agent_task_status`` or waits on its
  inbox, where every update arrives. A task may grant its assignee memory tools
  on the delegator's namespace (``grant``: read tools and memory_store, never a
  delete) for as long as the task is open: the assignee passes ``task_id`` with
  the memory call.
* **Delegation chains.** An assignee may delegate part of its task
  (``parent_task``). Like SMCP's delegation chains (A2A spec §6), each hop can
  only narrow: the grant is a subset of its parent's, the lifetime no longer,
  the hop budget one less, and no agent appears twice. Every participant up the
  chain can see the sub-tasks; ending or cancelling a task cancels what was
  delegated from it.
* **Policy.** Who may message or delegate to whom (``HubPolicy``); without a
  policy every agent of the server may contact every other. An agent may always
  answer whoever wrote to it.
* **Audit.** Every hub event, refusals included, goes to an append-only,
  hash-chained JSON-lines log: who, what, to whom, sizes and statuses, never a
  message body. ``verify_audit`` (or ``python -m
  zettelkasten_memory.adapters.smcp_hub verify-audit FILE``) checks the chain.
"""

from __future__ import annotations

import base64
import contextlib
import fnmatch
import hashlib
import json
import logging
import os
import secrets
import threading
import time
from collections import deque
from pathlib import Path
from typing import Any, Callable, Iterable, Iterator, Mapping

logger = logging.getLogger(__name__)

import re as _re

AGENT_RE = _re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,63}")

# What a task may grant its assignee on the delegator's namespace: reading, and storing
# findings. Never a delete: nothing delegated can remove what somebody else kept.
GRANTABLE = frozenset(
    {
        "memory_search",
        "memory_get",
        "memory_connections",
        "memory_reflect",
        "memory_history",
        "memory_stats",
        "memory_graph",
        "memory_store",
    }
)
KINDS = frozenset({"message", "delegate"})
ACTIVE = ("pending", "accepted", "running")
TERMINAL = ("done", "failed", "rejected", "cancelled", "expired")
# what the assignee may move a task to, from each state
_NEXT = {
    "pending": {"accepted", "rejected", "running", "done", "failed"},
    "accepted": {"running", "done", "failed"},
    "running": {"running", "done", "failed"},
}
DEFAULT_DEPTH = 3  # links a chain may have unless the root task says otherwise
MAX_DEPTH = 8  # whatever it says (SMCP's ceiling too)
MAX_WAIT = 25.0  # seconds an inbox call may wait for mail (clients time out at 30)
DAY = 86_400.0
PRESENCE_STALE = 120.0  # a server process silent this long has stopped: its presence is gone
COMPACT_RECORDS = 2_000  # journal records (or bytes, below) before it is folded into a snapshot
COMPACT_BYTES = 8 << 20
_KINDS = (
    "profiles",
    "messages",
    "tasks",
    "contacts",
    "last_seen",
    "homes",
    "presence",
    "procs",
    "replies",
)


class HubError(ValueError):
    """A hub call that was refused or malformed; the message is for the caller."""


# -- parameters ---------------------------------------------------------------


def _str(params: dict, key: str, *, required: bool = False, limit: int = 0) -> str | None:
    value = params.get(key)
    if value is None or value == "":
        if required:
            raise HubError(f"{key} is required")
        return None
    if not isinstance(value, str):
        raise HubError(f"{key} must be a string")
    if limit and len(value) > limit:
        raise HubError(f"{key} is longer than {limit} characters")
    return value


def _strs(params: dict, key: str, *, limit: int = 64) -> list[str] | None:
    value = params.get(key)
    if value is None:
        return None
    if isinstance(value, str):
        value = [v.strip() for v in value.split(",") if v.strip()]
    if not isinstance(value, list) or not all(isinstance(v, str) for v in value):
        raise HubError(f"{key} must be a list of strings")
    if len(value) > limit:
        raise HubError(f"{key} lists more than {limit} entries")
    return list(dict.fromkeys(value))


def _num(params: dict, key: str, default: float) -> float:
    value = params.get(key, default)
    if value is None or value == "":
        return default
    try:
        number = float(value)
    except (TypeError, ValueError):
        raise HubError(f"{key} must be a number") from None
    if number != number or number < 0:
        raise HubError(f"{key} must be a non-negative number")
    return number


def _agent_name(value: Any, what: str = "to") -> str:
    if not isinstance(value, str) or not AGENT_RE.fullmatch(value):
        raise HubError(f"{what} must be an agent name (letters, digits, . _ -)")
    return value


# -- policy -------------------------------------------------------------------


class HubPolicy:
    """Who may message or delegate to whom.

    ``{"groups": {"ops": ["alice", "bob"]},
       "same_namespace": true,
       "rules": [{"from": "@ops", "to": "*", "allow": ["message", "delegate"]},
                 {"from": "*", "to": "oncall", "allow": ["message"]}]}``

    A pattern is an agent name, a glob (``build-*``), or ``@group``. Agents of a
    federated node appear as ``node:<node id>/<user>``. A request is allowed when
    any rule allows it, or (``same_namespace``) when both agents belong to one
    namespace: an agent belongs to its keys' namespaces, a federated user to the
    namespace it is mapped to. ``HubPolicy(None)`` allows everything;
    ``HubPolicy.same_namespace_only()`` only the namespace rule. An agent may
    always message itself and answer whoever wrote to it (the hub checks that,
    not the policy)."""

    def __init__(self, spec: dict | None) -> None:
        self.open = spec is None
        self.same_namespace = False
        self.groups: dict[str, set[str]] = {}
        self.rules: list[tuple[str, str, frozenset[str]]] = []
        if spec is None:
            return
        if not isinstance(spec, dict) or set(spec) - {"groups", "rules", "same_namespace"}:
            raise ValueError("hub policy: an object with 'groups', 'rules' and 'same_namespace'")
        same = spec.get("same_namespace", False)
        if not isinstance(same, bool):
            raise ValueError("hub policy: 'same_namespace' is true or false")
        self.same_namespace = same
        groups = spec.get("groups") or {}
        if not isinstance(groups, dict):
            raise ValueError("hub policy: 'groups' maps a name to a list of agents")
        for name, members in groups.items():
            if not isinstance(members, list) or not all(isinstance(m, str) for m in members):
                raise ValueError(f"hub policy: group {name!r} must list agent names")
            self.groups[name] = set(members)
        rules = spec.get("rules") or []
        if not isinstance(rules, list):
            raise ValueError("hub policy: 'rules' is a list")
        for i, rule in enumerate(rules):
            if not isinstance(rule, dict) or set(rule) - {"from", "to", "allow"}:
                raise ValueError(f"hub policy: rule {i} takes from, to and allow")
            frm, to, allow = rule.get("from"), rule.get("to"), rule.get("allow")
            if not isinstance(frm, str) or not isinstance(to, str) or not frm or not to:
                raise ValueError(f"hub policy: rule {i} needs from and to patterns")
            if not isinstance(allow, list) or not allow or set(allow) - KINDS:
                raise ValueError(f"hub policy: rule {i} allow is a list of {sorted(KINDS)}")
            for pattern in (frm, to):
                if pattern.startswith("@") and pattern[1:] not in self.groups:
                    raise ValueError(f"hub policy: rule {i} names unknown group {pattern}")
            self.rules.append((frm, to, frozenset(allow)))

    @classmethod
    def same_namespace_only(cls) -> "HubPolicy":
        return cls({"same_namespace": True})

    @classmethod
    def from_setting(cls, value: str, default: str = "open") -> "HubPolicy":
        """A policy from a setting: ``open``, ``same-namespace``, inline JSON, or a JSON
        file path; empty means ``default``."""
        value = (value or "").strip() or default
        if value == "open":
            return cls(None)
        if value in ("same-namespace", "same_namespace", "namespace"):
            return cls.same_namespace_only()
        text = value if value.startswith("{") else Path(value).expanduser().read_text("utf-8")
        try:
            return cls(json.loads(text))
        except json.JSONDecodeError as exc:
            raise ValueError(f"hub policy is not valid JSON: {exc}") from None

    def _match(self, pattern: str, agent: str) -> bool:
        if pattern.startswith("@"):
            return agent in self.groups.get(pattern[1:], ())
        return fnmatch.fnmatchcase(agent, pattern)

    def allows(
        self,
        sender: str,
        recipient: str,
        kind: str,
        same_namespace: Callable[[], bool] | None = None,
    ) -> bool:
        if self.open or sender == recipient:
            return True
        if self.same_namespace and same_namespace is not None and same_namespace():
            return True
        return any(
            kind in allow and self._match(frm, sender) and self._match(to, recipient)
            for frm, to, allow in self.rules
        )


# -- audit --------------------------------------------------------------------


def _entry_hash(prev: str, entry: dict) -> str:
    body = json.dumps(entry, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256((prev + "\n" + body).encode()).hexdigest()


def _last_lines(path: Path, n: int) -> list[bytes]:
    """The last ``n`` non-empty lines of a file, read from its end."""
    with path.open("rb") as fh:
        fh.seek(0, os.SEEK_END)
        end = pos = fh.tell()
        data = b""
        while pos > 0 and data.count(b"\n") <= n:
            step = min(65_536, pos)
            pos -= step
            fh.seek(pos)
            data = fh.read(step) + data
    lines = [line for line in data.split(b"\n") if line.strip()]
    if pos > 0 and lines:  # the first one may be cut
        lines = lines[1:]
    return lines[-n:] if end else []


class AuditSink:
    """A copy of every audit entry, kept where the server's host cannot rewrite it.

    ``file:/mnt/worm/hub-audit.jsonl`` (or a bare path) appends to a second file:
    another disk, an append-only (``chattr +a``) file, a remote mount.
    ``syslog://host:514`` (UDP), ``syslog+tcp://host:6514`` send each entry to a
    syslog collector. ``https://collector/ingest`` posts batches of JSON lines
    (``Authorization: Bearer $ZETTEL_SMCP_HUB_AUDIT_SINK_TOKEN`` when set).

    Entries go out from a background thread, so a slow sink never holds up a
    call; what cannot be sent is retried, and kept (up to ``backlog`` entries)
    while the sink is down. ``python -m zettelkasten_memory.adapters.smcp_hub
    verify-audit LOG --against COPY`` then finds a log rewritten on the host."""

    def __init__(self, target: str, *, token: str | None = None, backlog: int = 100_000) -> None:
        import queue

        self.target = target
        self.token = token
        self._queue: queue.Queue = queue.Queue(maxsize=backlog)
        self._dropped = 0
        self._send = self._sender(target)
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, name="hub-audit-sink", daemon=True)
        self._thread.start()

    @classmethod
    def from_setting(cls, value: str, token: str | None = None) -> "AuditSink | None":
        value = (value or "").strip()
        return cls(value, token=token) if value else None

    def _sender(self, target: str) -> Callable[[list[str]], None]:
        from urllib.parse import urlsplit

        if target.startswith(("http://", "https://")):
            import urllib.request

            def post(lines: list[str]) -> None:
                req = urllib.request.Request(
                    target,
                    data=("\n".join(lines) + "\n").encode(),
                    method="POST",
                    headers={"Content-Type": "application/x-ndjson"},
                )
                if self.token:
                    req.add_header("Authorization", f"Bearer {self.token}")
                with urllib.request.urlopen(req, timeout=10) as resp:
                    if resp.status >= 300:
                        raise OSError(f"audit sink answered {resp.status}")

            return post
        if target.startswith(("syslog://", "syslog+tcp://")):
            import logging.handlers
            import socket

            url = urlsplit(target)
            handler = logging.handlers.SysLogHandler(
                address=(url.hostname or "localhost", url.port or 514),
                facility=logging.handlers.SysLogHandler.LOG_AUTH,
                socktype=socket.SOCK_STREAM if url.scheme == "syslog+tcp" else socket.SOCK_DGRAM,
            )
            handler.append_nul = False

            def syslog(lines: list[str]) -> None:
                for line in lines:
                    record = logging.LogRecord(
                        "zettel-hub-audit",
                        logging.INFO,
                        "",
                        0,
                        "zettel-hub-audit: " + line,
                        (),
                        None,
                    )
                    handler.emit(record)

            return syslog
        path = Path(target[5:] if target.startswith("file:") else target).expanduser()

        def append(lines: list[str]) -> None:
            path.parent.mkdir(parents=True, exist_ok=True)
            fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)
            try:
                os.write(fd, ("\n".join(lines) + "\n").encode())
                os.fsync(fd)
            finally:
                os.close(fd)

        return append

    def put(self, entry: dict) -> None:
        import queue

        try:
            self._queue.put_nowait(json.dumps(entry, sort_keys=True, ensure_ascii=False))
        except queue.Full:
            self._dropped += 1
            if self._dropped in (1, 100, 10_000) or self._dropped % 100_000 == 0:
                logger.error(
                    "audit sink %s is behind: %d entries not copied", self.target, self._dropped
                )

    def _run(self) -> None:
        import queue

        batch: list[str] = []
        delay = 1.0
        while True:
            if not batch:
                try:
                    batch.append(self._queue.get(timeout=0.5))
                except queue.Empty:
                    if self._stop.is_set():
                        return
                    continue
            while len(batch) < 500:
                try:
                    batch.append(self._queue.get_nowait())
                except queue.Empty:
                    break
            try:
                self._send(batch)
                batch, delay = [], 1.0
            except Exception as exc:  # noqa: BLE001 - kept and retried
                logger.warning(
                    "audit sink %s failed (%s); retrying in %.0fs", self.target, exc, delay
                )
                if self._stop.wait(delay):
                    logger.error(
                        "audit sink %s: stopping with %d entries not copied",
                        self.target,
                        len(batch) + self._queue.qsize(),
                    )
                    return
                delay = min(delay * 2, 60.0)

    def close(self, timeout: float = 5.0) -> None:
        """Send what is queued (for up to ``timeout`` seconds), then stop."""
        deadline = time.monotonic() + timeout
        while not self._queue.empty() and time.monotonic() < deadline:
            time.sleep(0.05)
        self._stop.set()
        self._thread.join(max(0.0, deadline - time.monotonic()) + 0.5)


class AuditLog:
    """Append-only JSON lines, each carrying the hash of the one before: a line
    removed or changed breaks the chain from there on. Several server processes
    may share one file (each entry is appended under the file's lock, after the
    last one written by any of them). ``sink`` gets a copy of every entry, off
    the host. Without a path the last ``keep`` entries are kept in memory only."""

    def __init__(
        self,
        path: str | os.PathLike | None = None,
        keep: int = 10_000,
        sink: AuditSink | None = None,
    ) -> None:
        self.path = Path(path).expanduser() if path else None
        self.sink = sink
        self._recent: deque[dict] = deque(maxlen=keep)
        self._lock = threading.Lock()
        self._seq, self._prev = 0, ""
        self._stamp: Any = None

    def _catch_up(self) -> None:
        """Continue from the last entry in the file (another process may have written it)."""
        from zettelkasten_memory.storelock import file_stamp

        stamp = file_stamp(self.path)
        if stamp == self._stamp:
            return
        last = _last_lines(self.path, 1) if stamp is not None else []
        if last:
            entry = json.loads(last[0])
            self._seq, self._prev = int(entry["seq"]), str(entry["hash"])
        self._stamp = stamp

    def record(self, event: str, **fields: Any) -> dict:
        with self._lock:
            if self.path is not None:
                from zettelkasten_memory.storelock import file_stamp, store_lock

                self.path.parent.mkdir(parents=True, exist_ok=True)
                with store_lock(self.path):
                    self._catch_up()
                    entry = self._entry(event, fields)
                    fd = os.open(self.path, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)
                    try:
                        os.write(
                            fd,
                            (json.dumps(entry, sort_keys=True, ensure_ascii=False) + "\n").encode(),
                        )
                    finally:
                        os.close(fd)
                    self._stamp = file_stamp(self.path)
            else:
                entry = self._entry(event, fields)
            self._seq, self._prev = entry["seq"], entry["hash"]
            self._recent.append(entry)
        if self.sink is not None:
            self.sink.put(entry)
        if event == "refused":
            logger.warning(
                "hub refused %s", {k: v for k, v in entry.items() if k not in ("prev", "hash")}
            )
        return entry

    def _entry(self, event: str, fields: dict) -> dict:
        entry = {
            "seq": self._seq + 1,
            "at": round(time.time(), 3),
            "event": event,
            **{k: v for k, v in fields.items() if v is not None},
            "prev": self._prev,
        }
        entry["hash"] = _entry_hash(self._prev, entry)
        return entry

    def tail(self, limit: int = 50, agent: str | None = None) -> list[dict]:
        if self.path is not None and self.path.exists():
            # every process's entries are in the file; with a filter, look further back
            lines = _last_lines(self.path, limit if not agent else max(limit * 20, 10_000))
            entries = [json.loads(line) for line in lines]
        else:
            entries = list(self._recent)
        if agent:
            entries = [e for e in entries if agent in (e.get("agent"), e.get("to"))]
        return entries[-limit:]

    def close(self) -> None:
        if self.sink is not None:
            self.sink.close()


def _copy_entries(path: str | os.PathLike) -> list[dict]:
    """The audit entries in a sink's copy: JSON lines, possibly behind a syslog prefix."""
    out = []
    with Path(path).open(encoding="utf-8", errors="replace") as fh:
        for line in fh:
            start = line.find("{")
            if start < 0:
                continue
            try:
                entry = json.loads(line[start:])
            except json.JSONDecodeError:
                continue
            if isinstance(entry, dict) and "seq" in entry and "hash" in entry:
                out.append(entry)
    return out


def verify_audit(
    path: str | os.PathLike, against: str | os.PathLike | None = None
) -> tuple[bool, int, str]:
    """Check an audit file's chain: (intact, entries checked, what broke).

    With ``against`` (the copy an ``AuditSink`` kept), every entry of the copy
    must also be in the file, unchanged: that finds a file rewritten from some
    line on, or cut short, which the chain alone cannot."""
    prev, seq, n = "", 0, 0
    hashes: dict[int, str] = {}
    with Path(path).open(encoding="utf-8") as fh:
        for n, line in enumerate((l for l in fh if l.strip()), start=1):
            try:
                entry = json.loads(line)
            except json.JSONDecodeError:
                return False, n - 1, f"line {n} is not JSON"
            claimed = entry.pop("hash", None)
            if entry.get("prev") != prev:
                return False, n - 1, f"entry {n} does not follow entry {n - 1}"
            if entry.get("seq") != seq + 1:
                return (
                    False,
                    n - 1,
                    f"entry {n} has sequence {entry.get('seq')}, expected {seq + 1}",
                )
            if _entry_hash(prev, entry) != claimed:
                return False, n - 1, f"entry {n} was changed"
            prev, seq = claimed, entry["seq"]
            hashes[seq] = claimed
    if against is None:
        return True, n, ""
    copies = _copy_entries(against)
    for entry in sorted(copies, key=lambda e: e["seq"]):
        claimed = entry.pop("hash")
        if _entry_hash(str(entry.get("prev", "")), entry) != claimed:
            return False, n, f"copy entry {entry['seq']} does not match its own hash"
        mine = hashes.get(entry["seq"])
        if mine is None:
            return False, n, f"entry {entry['seq']} is in the copy but missing here (cut short)"
        if mine != claimed:
            return False, n, f"entry {entry['seq']} differs from the copy (rewritten)"
    return True, n, f"{len(copies)} entries match the copy"


# -- the hub ------------------------------------------------------------------


class AgentHub:
    """Registry, mailboxes and delegated tasks for the agents of one server.

    Thread-safe, and safe for several server processes sharing one data
    directory. State lives in ``state_path`` (a snapshot, encrypted with the
    memory key when ``encrypt`` says so) plus ``<state_path>.journal``: every
    change appends one record (encrypted with a key kept inside the encrypted
    snapshot, bound to its position) instead of rewriting everything, and the
    journal is folded into a new snapshot from time to time. Each call holds the
    files' lock and first reads what other processes appended, so they all see
    one hub: presence, mailboxes and tasks included."""

    def __init__(
        self,
        policy: HubPolicy | None = None,
        *,
        state_path: str | os.PathLike | None = None,
        encrypt: bool | str = "auto",
        audit: AuditLog | None = None,
        known_agents: Iterable[str] = (),
        agent_namespaces: Mapping[str, Iterable[str]] | None = None,
        federated_namespaces: Mapping[str, str] | None = None,
        max_bytes: int = 65_536,
        inbox_limit: int = 1_000,
        default_ttl: float = 7 * DAY,
        max_ttl: float = 30 * DAY,
        clock: Callable[[], float] = time.time,
    ) -> None:
        self.policy = policy or HubPolicy(None)
        self.state_path = Path(state_path).expanduser() if state_path else None
        self.journal_path = Path(f"{self.state_path}.journal") if self.state_path else None
        self.encrypt = encrypt
        self.audit = audit or AuditLog(None)
        self.known = set(known_agents)
        # the namespaces each configured agent's keys are bound to (the "same namespace" rule)
        self.agent_namespaces = {a: set(ns) for a, ns in (agent_namespaces or {}).items()}
        self.known |= set(self.agent_namespaces)
        # federated user -> the namespace it is mapped to (agents named node:<node>/<user>)
        self.federated_namespaces = dict(federated_namespaces or {})
        self.max_bytes = max_bytes
        self.inbox_limit = inbox_limit
        self.default_ttl = min(default_ttl, max_ttl)
        self.max_ttl = max_ttl
        self.clock = clock
        self._lock = threading.RLock()
        # notified whenever the state changes (here or, once read, in another process)
        self.changed = threading.Condition(self._lock)
        self.profiles: dict[str, dict] = {}
        self.messages: dict[str, dict] = {}
        self.tasks: dict[str, dict] = {}
        # "recipient\nsender" -> until when the recipient may answer the sender
        self.contacts: dict[str, float] = {}
        self.last_seen: dict[str, float] = {}  # every agent that made a call, registered or not
        # namespaces an agent no key names was seen calling from (a front end's agents)
        self.homes: dict[str, list[str]] = {}
        # "agent\nprocess" -> open connections; process -> its last heartbeat
        self.presence: dict[str, int] = {}
        self.procs: dict[str, float] = {}
        # §9 reply tickets of forwarded tasks: ticket -> the signed results made for it
        self.replies: dict[str, dict] = {}
        # signs a result message (set by the server when it can: its federation key)
        self.result_signer: Callable[[dict], dict] | None = None
        self.node_id = ""
        self.proc = secrets.token_hex(6)
        self._dirty: dict[str, set] = {k: set() for k in _KINDS}
        self._seen_dirty: set[str] = set()
        self._force = False
        self._depth = 0
        self._jid, self._jkey, self._nrec, self._offset = "", None, 0, 0
        self._snap_stamp: Any = None
        self._journal_ok = False
        # called with an agent id whenever mail arrives for it (wakes a waiting inbox), and
        # with a task id whenever a task changes (wakes whoever waits on it)
        self.on_deliver: Callable[[str], None] | None = None
        self.on_task_change: Callable[[str], None] | None = None
        self._load()

    # -- state ----------------------------------------------------------------

    def _encrypting(self) -> bool:
        if self.encrypt is True:
            return True
        if self.encrypt == "auto":
            from zettelkasten_memory import crypto

            return crypto.key_configured()
        return False

    def _mark(self, kind: str, key: str) -> None:
        self._dirty[kind].add(key)

    def _load(self) -> None:
        with self._txn():
            upgrade = self._snap_stamp is not None and (
                not self._jid or (self._jkey is None and self._encrypting())
            )
            if upgrade:
                self._compact()  # an older or a plaintext snapshot: rewrite it as it should be
            self.procs[self.proc] = self.clock()
            self._mark("procs", self.proc)

    @contextlib.contextmanager
    def _txn(self) -> Iterator[None]:
        """Hold the hub (and its files, across processes), read what others wrote, and
        record what this changed on the way out. Re-entrant."""
        with self._lock:
            if self._depth:
                self._depth += 1
                try:
                    yield
                finally:
                    self._depth -= 1
                return
            self._depth = 1
            try:
                if self.state_path is None:
                    try:
                        yield
                    finally:
                        self._commit()
                else:
                    from zettelkasten_memory.storelock import store_lock

                    with store_lock(self.state_path):
                        self._sync()
                        try:
                            yield
                        finally:
                            self._commit()
            finally:
                self._depth = 0

    def _sync(self) -> None:
        from zettelkasten_memory.storelock import file_stamp

        if file_stamp(self.state_path) != self._snap_stamp:
            self._reload()
        else:
            self._read_journal()

    def poll(self) -> bool:
        """Read what other processes wrote, if anything; True if there was something
        (cheap when nothing changed: two stat calls)."""
        if self.state_path is None:
            return False
        from zettelkasten_memory.storelock import file_stamp

        snap = file_stamp(self.state_path)
        journal = file_stamp(self.journal_path)
        if snap == self._snap_stamp and journal is not None and journal[1] == self._offset:
            return False
        with self._txn():
            pass
        return True

    def _reload(self) -> None:
        """Read the snapshot and its journal from the start (first load, or another
        process folded the journal into a new snapshot)."""
        from zettelkasten_memory import crypto
        from zettelkasten_memory.storelock import file_stamp

        before = set(self.messages)
        stamps = {t: task["updated_at"] for t, task in self.tasks.items()}
        seen = dict(self.last_seen)
        stamp = file_stamp(self.state_path)
        if stamp is None:
            self._snap_stamp, self._jid, self._jkey, self._journal_ok = None, "", None, False
            return
        blob = self.state_path.read_bytes()
        if crypto.is_encrypted(blob):
            blob = crypto.decrypt_bytes(blob)
        elif self.encrypt is True:
            raise HubError(f"{self.state_path} is not encrypted, but encryption is required")
        state = json.loads(blob)
        if state.get("v") not in (1, 2):
            raise HubError(f"{self.state_path}: unknown hub state version {state.get('v')}")
        for kind in _KINDS:
            setattr(self, kind, state.get(kind, {}))
        for agent, at in seen.items():
            if at > self.last_seen.get(agent, 0.0):
                self.last_seen[agent] = at
        self._jid = state.get("jid", "") if state.get("v") == 2 else ""
        self._jkey = bytes.fromhex(state["jkey"]) if state.get("jkey") else None
        self._snap_stamp, self._offset, self._nrec, self._journal_ok = stamp, 0, 0, False
        if self._jid:
            self._read_journal(wake=False)
        for mid in set(self.messages) - before:
            self._woke_mail(self.messages[mid]["to"])
        for tid, task in self.tasks.items():
            if stamps.get(tid) != task["updated_at"]:
                self._woke_task(tid)

    def _aad(self, n: int) -> bytes:
        return f"zettel-hub-journal\n{self._jid}\n{n}".encode()

    def _seal(self, record: dict, n: int) -> dict:
        body = json.dumps(record, ensure_ascii=False).encode()
        if self._jkey is None:
            return {"n": n, "r": record}
        from cryptography.hazmat.primitives.ciphers.aead import AESGCM

        nonce = os.urandom(12)
        sealed = nonce + AESGCM(self._jkey).encrypt(nonce, body, self._aad(n))
        return {"n": n, "e": base64.b64encode(sealed).decode()}

    def _open(self, entry: dict, n: int) -> dict:
        if "e" in entry:
            if self._jkey is None:
                raise HubError(f"{self.journal_path}: an encrypted record, but no journal key")
            from cryptography.exceptions import InvalidTag
            from cryptography.hazmat.primitives.ciphers.aead import AESGCM

            sealed = base64.b64decode(entry["e"])
            try:
                body = AESGCM(self._jkey).decrypt(sealed[:12], sealed[12:], self._aad(n))
            except InvalidTag:
                raise HubError(f"{self.journal_path}: record {n} was altered or moved") from None
            return json.loads(body)
        if self._jkey is not None:
            raise HubError(f"{self.journal_path}: a plaintext record in an encrypted journal")
        return entry["r"]

    def _read_journal(self, wake: bool = True) -> None:
        if not self._jid:
            return
        try:
            fh = self.journal_path.open("rb")
        except FileNotFoundError:
            self._journal_ok = False
            return
        with fh:
            if self._offset == 0:
                header = fh.readline()
                try:
                    ok = header.endswith(b"\n") and json.loads(header).get("jid") == self._jid
                except ValueError:
                    ok = False
                self._journal_ok = ok
                if not ok:  # left from before the last snapshot: its records are in it
                    return
                self._offset = len(header)
            fh.seek(self._offset)
            data = fh.read()
        for raw in data.split(b"\n")[:-1]:  # a last line without newline: a crashed write
            self._offset += len(raw) + 1
            if not raw.strip():
                continue
            entry = json.loads(raw)
            n = int(entry.get("n", 0))
            if n != self._nrec + 1:
                raise HubError(f"{self.journal_path}: record {n} where {self._nrec + 1} belongs")
            self._apply(self._open(entry, n), wake)
            self._nrec = n

    def _apply(self, record: dict, wake: bool = True) -> None:
        for kind, items in (record.get("set") or {}).items():
            if kind not in _KINDS:
                continue
            store = getattr(self, kind)
            for key, value in items.items():
                if kind == "messages" and key not in store and wake:
                    self._woke_mail(value["to"])
                if kind == "last_seen":
                    value = max(value, store.get(key, 0.0))
                store[key] = value
                if kind == "tasks" and wake:
                    self._woke_task(key)
        for kind, keys in (record.get("del") or {}).items():
            if kind in _KINDS:
                store = getattr(self, kind)
                for key in keys:
                    store.pop(key, None)
        self.changed.notify_all()

    def _woke_mail(self, agent: str) -> None:
        if self.on_deliver is not None:
            try:
                self.on_deliver(agent)
            except Exception:  # noqa: BLE001 - a failed wake-up only delays delivery
                logger.exception("waking %s's inbox failed", agent)

    def _woke_task(self, task_id: str) -> None:
        if self.on_task_change is not None:
            try:
                self.on_task_change(task_id)
            except Exception:  # noqa: BLE001
                logger.exception("waking whoever waits on %s failed", task_id)

    def _changes(self) -> dict | None:
        if self._force:
            self._dirty["last_seen"] |= self._seen_dirty
            self._seen_dirty.clear()
            self._force = False
        if not any(self._dirty.values()):
            return None
        self._dirty["last_seen"] |= self._seen_dirty
        self._seen_dirty.clear()
        sets: dict[str, dict] = {}
        dels: dict[str, list] = {}
        for kind in _KINDS:
            store = getattr(self, kind)
            for key in self._dirty[kind]:
                if key in store:
                    sets.setdefault(kind, {})[key] = store[key]
                else:
                    dels.setdefault(kind, []).append(key)
            self._dirty[kind].clear()
        for tid in sets.get("tasks", {}):
            self._woke_task(tid)
        return {"set": sets, "del": dels}

    def _commit(self) -> None:
        record = self._changes()
        if record is None:
            return
        self.changed.notify_all()
        if self.state_path is None:
            return
        if not self._journal_ok or not self._jid or (self._jkey is None and self._encrypting()):
            self._compact()
            return
        size = self.journal_path.stat().st_size
        if size != self._offset:  # the torn end of a write that crashed
            os.truncate(self.journal_path, self._offset)
        n = self._nrec + 1
        line = (json.dumps(self._seal(record, n), ensure_ascii=False) + "\n").encode()
        fd = os.open(self.journal_path, os.O_WRONLY | os.O_APPEND)
        try:
            os.write(fd, line)
            os.fsync(fd)
        finally:
            os.close(fd)
        self._offset += len(line)
        self._nrec = n
        if self._nrec >= COMPACT_RECORDS or self._offset >= COMPACT_BYTES:
            self._compact()

    def _compact(self) -> None:
        """Write everything as a new snapshot with a new, empty journal."""
        from zettelkasten_memory import crypto
        from zettelkasten_memory.storelock import atomic_write, file_stamp

        encrypting = self._encrypting()
        jid, jkey = secrets.token_hex(8), (os.urandom(32) if encrypting else None)
        state = {"v": 2, "jid": jid, "jkey": jkey.hex() if jkey else None}
        state.update({kind: getattr(self, kind) for kind in _KINDS})
        blob = json.dumps(state, ensure_ascii=False).encode()
        if encrypting:
            blob = crypto.encrypt_bytes(blob)
        atomic_write(self.state_path, blob)
        header = (json.dumps({"v": 2, "jid": jid}) + "\n").encode()
        atomic_write(self.journal_path, header)
        for path in (self.state_path, self.journal_path):
            try:
                os.chmod(path, 0o600)
            except OSError:  # pragma: no cover - e.g. a filesystem without modes
                pass
        self._jid, self._jkey, self._nrec, self._offset = jid, jkey, 0, len(header)
        self._snap_stamp, self._journal_ok = file_stamp(self.state_path), True
        for kind in _KINDS:
            self._dirty[kind].clear()
        self._seen_dirty.clear()

    def flush(self) -> None:
        """Heartbeat this process (presence) and save when agents were last seen."""
        with self._txn():
            self.procs[self.proc] = self.clock()
            self._mark("procs", self.proc)
            self._force = True

    def close(self) -> None:
        """This process stops serving: its connections are no longer anyone's presence."""
        with self._txn():
            for key in [k for k in self.presence if k.endswith("\n" + self.proc)]:
                del self.presence[key]
                self._mark("presence", key)
            self.procs.pop(self.proc, None)
            self._mark("procs", self.proc)
            self._force = True

    def _size(self, *values: Any) -> int:
        return len(json.dumps(values, ensure_ascii=False, default=str).encode())

    def _check_size(self, *values: Any) -> int:
        size = self._size(*values)
        if size > self.max_bytes:
            raise HubError(f"too large: {size:,} bytes (at most {self.max_bytes:,})")
        return size

    def _ttl(self, params: dict, ceiling: float | None = None) -> float:
        ttl = min(_num(params, "ttl_seconds", self.default_ttl), self.max_ttl)
        if ttl <= 0:
            raise HubError("ttl_seconds must be positive")
        expires = self.clock() + ttl
        return min(expires, ceiling) if ceiling is not None else expires

    def _known(self, agent: str) -> bool:
        return agent in self.known or agent in self.profiles

    def _refuse(self, agent: str, action: str, reason: str, **fields: Any) -> HubError:
        self.audit.record("refused", agent=agent, action=action, reason=reason, **fields)
        return HubError(reason)

    def expire(self) -> int:
        """Drop expired mail, expire overdue tasks, forget finished ones and the presence
        of processes that stopped without saying so; returns how many things changed."""
        with self._txn():
            now, changed = self.clock(), 0
            for mid in [m for m, msg in self.messages.items() if msg["expires_at"] <= now]:
                del self.messages[mid]
                self._mark("messages", mid)
                changed += 1
            for task in list(self.tasks.values()):
                if task["status"] in ACTIVE and task["expires_at"] <= now:
                    self._finish(task, "expired", "system", "its time ran out")
                    changed += 1
            for tid in [
                t
                for t, task in self.tasks.items()
                if task["status"] in TERMINAL and task["updated_at"] + self.max_ttl <= now
            ]:
                del self.tasks[tid]
                self._mark("tasks", tid)
                changed += 1
            for key in [k for k, until in self.contacts.items() if until <= now]:
                del self.contacts[key]
                self._mark("contacts", key)
                changed += 1
            for ticket in [
                t
                for t, r in self.replies.items()
                if r["accept_until"] <= now or (r["final"] and r["acked"] >= r["seq"])
            ]:
                del self.replies[ticket]
                self._mark("replies", ticket)
                changed += 1
            for proc in [
                p
                for p, beat in self.procs.items()
                if p != self.proc and now - beat > PRESENCE_STALE
            ]:
                del self.procs[proc]
                self._mark("procs", proc)
                for key in [k for k in self.presence if k.endswith("\n" + proc)]:
                    del self.presence[key]
                    self._mark("presence", key)
                changed += 1
            return changed

    # -- presence ---------------------------------------------------------------

    def connected(self, agent: str) -> None:
        with self._txn():
            key = f"{agent}\n{self.proc}"
            self.presence[key] = self.presence.get(key, 0) + 1
            self._mark("presence", key)
            self.procs[self.proc] = self.clock()
            self._mark("procs", self.proc)
            self._touch(agent)

    def disconnected(self, agent: str) -> None:
        with self._txn():
            key = f"{agent}\n{self.proc}"
            left = self.presence.get(key, 0) - 1
            if left > 0:
                self.presence[key] = left
            else:
                self.presence.pop(key, None)
            self._mark("presence", key)
            self._touch(agent)

    def online(self) -> set[str]:
        """The agents with an open connection to a live server process."""
        with self._txn():
            now = self.clock()
            alive = {
                p
                for p, beat in self.procs.items()
                if p == self.proc or now - beat <= PRESENCE_STALE
            }
            return {
                key.split("\n", 1)[0]
                for key, count in self.presence.items()
                if count > 0 and key.split("\n", 1)[1] in alive
            }

    def seen(self, agent: str) -> None:
        """The agent made a call (saved with the next change or heartbeat)."""
        with self._lock:
            self._touch(agent)

    def _touch(self, agent: str) -> None:
        self.last_seen[agent] = self.clock()
        self._seen_dirty.add(agent)

    def namespaces_of(self, agent: str) -> set[str]:
        """The namespaces ``agent`` belongs to: its keys', the one its federated user is
        mapped to, or those a front end called for it from."""
        if agent in self.agent_namespaces:
            return self.agent_namespaces[agent]
        if agent.startswith("node:") and "/" in agent:
            ns = self.federated_namespaces.get(agent.split("/", 1)[1])
            return {ns} if ns else set()
        return set(self.homes.get(agent, ()))

    # -- delivery ---------------------------------------------------------------

    def _deliver(
        self, sender: str, to: str, kind: str, *, system: bool = False, **fields: Any
    ) -> dict:
        if not system and self.inbox_limit:
            pending = sum(1 for m in self.messages.values() if m["to"] == to)
            if pending >= self.inbox_limit:
                raise self._refuse(
                    sender, kind, f"{to}'s inbox is full ({self.inbox_limit:,} unread)", to=to
                )
        now = self.clock()
        msg = {
            "id": "msg_" + secrets.token_hex(8),
            "from": sender,
            "to": to,
            "kind": kind,
            "sent_at": now,
            "expires_at": fields.pop("expires_at", now + self.default_ttl),
            **{k: v for k, v in fields.items() if v is not None},
        }
        self.messages[msg["id"]] = msg
        self._mark("messages", msg["id"])
        # whoever got mail may answer its sender for as long as that mail could be read
        key = f"{to}\n{sender}"
        self.contacts[key] = max(self.contacts.get(key, 0.0), now + self.max_ttl)
        self._mark("contacts", key)
        self._woke_mail(to)
        return msg

    def _may(self, sender: str, to: str, kind: str) -> bool:
        def same_namespace() -> bool:
            return bool(self.namespaces_of(sender) & self.namespaces_of(to))

        if self.policy.allows(sender, to, kind, same_namespace):
            return True
        # an answer to whoever wrote is always allowed
        return kind == "message" and self.contacts.get(f"{sender}\n{to}", 0.0) > self.clock()

    # -- tools ------------------------------------------------------------------

    def call(
        self,
        agent: str,
        tool: str,
        params: dict | None,
        *,
        namespace: str = "",
        admin: bool = False,
    ) -> Any:
        """Run hub tool ``tool`` for the authenticated ``agent``; ``namespace`` is the
        memory the call is bound to (what a delegated task may grant)."""
        params = dict(params or {})
        handler = {
            "agent_register": lambda: self.register(agent, params),
            "agent_list": lambda: self.list_agents(agent, params),
            "agent_send": lambda: self.send(agent, params),
            "agent_inbox": lambda: self.inbox(agent, params),
            "agent_ack": lambda: self.ack(agent, params),
            "agent_delegate": lambda: self.delegate(agent, params, namespace),
            "agent_task_update": lambda: self.task_update(agent, params),
            "agent_task_status": lambda: self.task_status(agent, params),
            "agent_tasks": lambda: self.list_tasks(agent, params),
            "agent_task_cancel": lambda: self.cancel(agent, params),
            "agent_audit": lambda: self.audit_tail(agent, params, admin),
        }.get(tool)
        if handler is None:
            raise HubError(f"no hub tool {tool!r}")
        with self._txn():
            self.expire()
            self._touch(agent)
            if namespace and agent not in self.agent_namespaces and not agent.startswith("node:"):
                homes = self.homes.setdefault(agent, [])
                if namespace not in homes:  # a front end's agent: where it was called from
                    homes.append(namespace)
                    self._mark("homes", agent)
            return handler()

    def register(self, agent: str, params: dict) -> dict:
        description = _str(params, "description", limit=2_000) or ""
        skills = _strs(params, "skills") or []
        metadata = params.get("metadata") or {}
        if not isinstance(metadata, dict):
            raise HubError("metadata must be an object")
        self._check_size(description, skills, metadata)
        now = self.clock()
        first = agent not in self.profiles
        profile = self.profiles.setdefault(agent, {"registered_at": now})
        profile.update(description=description, skills=skills, metadata=metadata, updated_at=now)
        self._mark("profiles", agent)
        self.audit.record("register", agent=agent, skills=len(skills), first=first or None)
        return self._view_agent(agent)

    def _view_agent(self, agent: str, online: set[str] | None = None) -> dict:
        profile = self.profiles.get(agent, {})
        return {
            "agent": agent,
            "online": agent in (self.online() if online is None else online),
            "last_seen": self.last_seen.get(agent),
            "registered": agent in self.profiles,
            "description": profile.get("description", ""),
            "skills": profile.get("skills", []),
            "metadata": profile.get("metadata", {}),
        }

    def list_agents(self, agent: str, params: dict) -> dict:
        skill = _str(params, "skill")
        online_only = bool(params.get("online_only", False))
        online = self.online()
        names = self.known | set(self.profiles) | online
        visible = [
            n
            for n in sorted(names)
            if n == agent or self._may(agent, n, "message") or self._may(agent, n, "delegate")
        ]
        agents = []
        for name in visible:
            view = self._view_agent(name, online)
            if skill and not any(
                fnmatch.fnmatchcase(s.lower(), skill.lower()) for s in view["skills"]
            ):
                continue
            if online_only and not view["online"]:
                continue
            view["may_message"] = self._may(agent, name, "message")
            view["may_delegate"] = name != agent and self._may(agent, name, "delegate")
            agents.append(view)
        return {"agents": agents, "you": agent}

    def send(self, agent: str, params: dict) -> dict:
        to = _agent_name(params.get("to"))
        body = params.get("body")
        if body is None or body == "":
            raise HubError("body is required")
        subject = _str(params, "subject", limit=300)
        reply_to = _str(params, "reply_to", limit=64)
        if not self._known(to):
            raise self._refuse(agent, "message", f"no agent named {to!r} on this server", to=to)
        if not self._may(agent, to, "message"):
            raise self._refuse(agent, "message", f"{agent} may not message {to}", to=to)
        size = self._check_size(body, subject)
        msg = self._deliver(
            agent,
            to,
            "message",
            body=body,
            subject=subject,
            reply_to=reply_to,
            expires_at=self._ttl(params),
        )
        self.audit.record("send", agent=agent, to=to, id=msg["id"], bytes=size)
        return {"message_id": msg["id"], "expires_at": msg["expires_at"]}

    def has_mail(self, agent: str, kind: str | None = None) -> bool:
        with self._txn():
            return any(
                m["to"] == agent and (kind is None or m["kind"] == kind)
                for m in self.messages.values()
            )

    def pending(self, agent: str) -> int:
        with self._txn():
            return sum(1 for m in self.messages.values() if m["to"] == agent)

    def inbox(self, agent: str, params: dict) -> dict:
        limit = max(1, min(int(_num(params, "limit", 20)), 200))
        kind = _str(params, "kind")
        mine = sorted(
            (
                m
                for m in self.messages.values()
                if m["to"] == agent and (kind is None or m["kind"] == kind)
            ),
            key=lambda m: m["sent_at"],
        )
        now, out = self.clock(), []
        for msg in mine[:limit]:
            first = "delivered_at" not in msg
            if first:
                msg["delivered_at"] = now
                self._mark("messages", msg["id"])
            out.append({k: v for k, v in msg.items() if k != "to"} | {"new": first})
        return {"messages": out, "more": max(0, len(mine) - limit)}

    def ack(self, agent: str, params: dict) -> dict:
        ids = _strs(params, "message_ids", limit=500) or []
        gone = [i for i in ids if self.messages.get(i, {}).get("to") == agent]
        for mid in gone:
            del self.messages[mid]
            self._mark("messages", mid)
        if gone:
            self.audit.record("ack", agent=agent, count=len(gone))
        return {"acked": len(gone), "unknown": len(ids) - len(gone)}

    # -- tasks ------------------------------------------------------------------

    def delegate(self, agent: str, params: dict, namespace: str = "") -> dict:
        to = _agent_name(params.get("to"))
        what = _str(params, "task", required=True, limit=10_000)
        task_input = params.get("input")
        grant = _strs(params, "grant", limit=len(GRANTABLE))
        parent_id = _str(params, "parent_task", limit=64)
        if to == agent:
            raise self._refuse(agent, "delegate", "an agent cannot delegate to itself", to=to)
        if not self._known(to):
            raise self._refuse(agent, "delegate", f"no agent named {to!r} on this server", to=to)
        if not self._may(agent, to, "delegate"):
            raise self._refuse(agent, "delegate", f"{agent} may not delegate to {to}", to=to)
        if grant and set(grant) - GRANTABLE:
            raise self._refuse(
                agent,
                "delegate",
                f"a task can grant only {sorted(GRANTABLE)} (never a delete)",
                to=to,
            )
        size = self._check_size(what, task_input)

        if parent_id:
            parent = self.tasks.get(parent_id)
            if parent is None or parent["to"] != agent:
                raise self._refuse(
                    agent,
                    "delegate",
                    "parent_task is not a task assigned to you",
                    to=to,
                    task_id=parent_id,
                )
            if parent["status"] not in ACTIVE:
                raise self._refuse(
                    agent,
                    "delegate",
                    f"parent task is {parent['status']}",
                    to=to,
                    task_id=parent_id,
                )
            if parent["depth_left"] < 1:
                raise self._refuse(
                    agent,
                    "delegate",
                    "the delegation budget of this chain is used up",
                    to=to,
                    task_id=parent_id,
                )
            if to in parent["chain"]:
                raise self._refuse(
                    agent,
                    "delegate",
                    f"{to} is already in this chain (a loop)",
                    to=to,
                    task_id=parent_id,
                )
            if grant:
                held = (parent.get("grant") or {}).get("tools", [])
                wider = sorted(set(grant) - set(held))
                if wider:
                    raise self._refuse(
                        agent,
                        "delegate",
                        f"a sub-task can grant only what its parent has; not {wider}",
                        to=to,
                        task_id=parent_id,
                    )
            chain = parent["chain"] + [to]
            depth_left = parent["depth_left"] - 1
            expires_at = self._ttl(params, ceiling=parent["expires_at"])
            grant_ns = (parent.get("grant") or {}).get("namespace")
            root = parent["root"]
        else:
            budget = int(_num(params, "max_depth", DEFAULT_DEPTH))
            if budget < 1:
                raise HubError("max_depth must be at least 1")
            chain = [agent, to]
            depth_left = min(budget, MAX_DEPTH) - 1
            expires_at = self._ttl(params)
            grant_ns = namespace or None
            root = None
            if grant and not grant_ns:
                raise HubError("this call is bound to no memory to grant")

        now = self.clock()
        task = {
            "id": "task_" + secrets.token_hex(8),
            "from": agent,
            "to": to,
            "task": what,
            "input": task_input,
            "status": "pending",
            "result": None,
            "note": None,
            "grant": {"namespace": grant_ns, "tools": grant} if grant else None,
            "parent": parent_id,
            "subtasks": [],
            "chain": chain,
            "depth_left": depth_left,
            "created_at": now,
            "updated_at": now,
            "expires_at": expires_at,
            "history": [{"status": "pending", "at": now, "by": agent}],
        }
        task["root"] = root or task["id"]
        self._deliver(
            agent, to, "task", task_id=task["id"], body=what, subject=None, expires_at=expires_at
        )
        self.tasks[task["id"]] = task
        self._mark("tasks", task["id"])
        if parent_id:
            self.tasks[parent_id]["subtasks"].append(task["id"])
            self._mark("tasks", parent_id)
        self.audit.record(
            "delegate",
            agent=agent,
            to=to,
            task_id=task["id"],
            parent=parent_id,
            grant=grant,
            depth_left=depth_left,
            bytes=size,
        )
        return self._view_task(task)

    def _view_task(self, task: dict) -> dict:
        return {k: v for k, v in task.items()}

    def _task_for(self, agent: str, params: dict, action: str) -> dict:
        tid = _str(params, "task_id", required=True, limit=64)
        task = self.tasks.get(tid)
        if task is None or agent not in task["chain"]:
            # not found and not yours look alike: ids of other people's tasks do not leak
            raise self._refuse(agent, action, f"no task {tid!r} of yours", task_id=tid)
        return task

    def _notify(self, task: dict, kind: str, to: str, by: str) -> None:
        if not AGENT_RE.fullmatch(to):  # a federated sender asks for status itself
            return
        self._deliver(
            by,
            to,
            kind,
            system=True,
            task_id=task["id"],
            body={"status": task["status"], "note": task["note"], "result": task["result"]},
            expires_at=max(task["expires_at"], self.clock() + self.default_ttl),
        )

    def _finish(self, task: dict, status: str, by: str, note: str | None) -> None:
        """Move ``task`` to a terminal status; what was delegated from it is cancelled."""
        now = self.clock()
        task.update(status=status, updated_at=now)
        if note is not None:
            task["note"] = note
        task["history"].append({"status": status, "at": now, "by": by})
        self._mark("tasks", task["id"])
        self._post_result(task)
        self.audit.record(
            "task_" + status if status in ("expired", "cancelled") else "task_update",
            agent=by,
            task_id=task["id"],
            status=status,
            to=task["from"] if by == task["to"] else task["to"],
        )
        if by != task["from"]:
            self._notify(task, "task_update", task["from"], task["to"] if by == task["to"] else by)
        if status in ("cancelled", "expired") and by != task["to"]:
            self._notify(task, "task_cancelled", task["to"], by)
        for sub_id in task["subtasks"]:
            sub = self.tasks.get(sub_id)
            if sub is not None and sub["status"] in ACTIVE:
                self._finish(sub, "cancelled", "system", f"parent task {task['id']} is {status}")

    def task_update(self, agent: str, params: dict) -> dict:
        task = self._task_for(agent, params, "task_update")
        if task["to"] != agent:
            raise self._refuse(
                agent, "task_update", "only the assignee updates a task", task_id=task["id"]
            )
        status = _str(params, "status", required=True)
        allowed = _NEXT.get(task["status"], set())
        if status not in allowed:
            raise HubError(
                f"a {task['status']} task cannot become {status!r}"
                + (f" (one of {sorted(allowed)})" if allowed else "")
            )
        note = _str(params, "note", limit=2_000)
        result = params.get("result")
        self._check_size(result, note)
        if result is not None:
            task["result"] = result
        if status in TERMINAL:
            self._finish(task, status, agent, note)
        else:
            now = self.clock()
            task.update(status=status, updated_at=now)
            if note is not None:
                task["note"] = note
            task["history"].append({"status": status, "at": now, "by": agent})
            self.audit.record(
                "task_update", agent=agent, task_id=task["id"], status=status, to=task["from"]
            )
            self._notify(task, "task_update", task["from"], agent)
            self._post_result(task)
        self._mark("tasks", task["id"])
        return self._view_task(task)

    def task_status(self, agent: str, params: dict) -> dict:
        task = self._task_for(agent, params, "task_status")
        view = self._view_task(task)
        view["subtask_status"] = {
            s: self.tasks[s]["status"] for s in task["subtasks"] if s in self.tasks
        }
        return view

    def list_tasks(self, agent: str, params: dict) -> dict:
        role = _str(params, "role") or "all"
        if role not in ("assigned", "delegated", "all"):
            raise HubError("role is assigned, delegated or all")
        status = _str(params, "status")
        limit = max(1, min(int(_num(params, "limit", 50)), 500))
        picked = [
            t
            for t in self.tasks.values()
            if (role in ("assigned", "all") and t["to"] == agent)
            or (role in ("delegated", "all") and t["from"] == agent)
        ]
        if status == "active":
            picked = [t for t in picked if t["status"] in ACTIVE]
        elif status:
            picked = [t for t in picked if t["status"] == status]
        picked.sort(key=lambda t: t["updated_at"], reverse=True)
        return {
            "tasks": [
                {
                    k: t[k]
                    for k in (
                        "id",
                        "from",
                        "to",
                        "task",
                        "status",
                        "updated_at",
                        "expires_at",
                        "parent",
                    )
                }
                for t in picked[:limit]
            ],
            "more": max(0, len(picked) - limit),
        }

    def cancel(self, agent: str, params: dict) -> dict:
        task = self._task_for(agent, params, "task_cancel")
        if task["to"] == agent:
            raise self._refuse(
                agent,
                "task_cancel",
                "the assignee rejects or fails a task; cancelling is for who delegated it",
                task_id=task["id"],
            )
        if task["status"] not in ACTIVE:
            raise HubError(f"the task is already {task['status']}")
        self._finish(task, "cancelled", agent, _str(params, "note", limit=2_000))
        return self._view_task(task)

    def audit_tail(self, agent: str, params: dict, admin: bool) -> dict:
        if not admin:
            raise self._refuse(agent, "audit", "only an admin key reads the audit log")
        limit = max(1, min(int(_num(params, "limit", 50)), 1_000))
        return {"entries": self.audit.tail(limit, _str(params, "about"))}

    # -- memory grants ----------------------------------------------------------

    def grant_namespace(self, agent: str, task_id: Any, tool: str) -> str:
        """The namespace ``agent`` may use ``tool`` on for ``task_id``; raises HubError."""
        with self._txn():
            self.expire()
            task = self.tasks.get(task_id) if isinstance(task_id, str) else None
            if task is None or task["to"] != agent:
                raise self._refuse(
                    agent,
                    "grant",
                    f"no task {task_id!r} assigned to you",
                    task_id=str(task_id)[:64],
                    tool=tool,
                )
            if task["status"] not in ACTIVE:
                raise self._refuse(
                    agent,
                    "grant",
                    f"task {task_id} is {task['status']}",
                    task_id=task_id,
                    tool=tool,
                )
            grant = task.get("grant") or {}
            if tool not in grant.get("tools", []):
                raise self._refuse(
                    agent,
                    "grant",
                    f"task {task_id} does not grant {tool}",
                    task_id=task_id,
                    tool=tool,
                )
            self.audit.record(
                "grant_used", agent=agent, task_id=task_id, tool=tool, to=task["from"]
            )
            return grant["namespace"]

    # -- federation -------------------------------------------------------------

    def external_delegate(
        self, sender: str, task: dict, path: list[str], reply: dict | None = None
    ) -> dict:
        """A task forwarded by a federated node (verified by the server) for a local
        agent. ``sender`` is ``node:<node>/<user>``; no memory is granted. ``reply``: a
        checked §9 reply ticket (with the proof's ``task_hash``): every change of the task
        then becomes a signed result for the node that sent it."""
        with self._txn():
            self.expire()
            if reply is not None and (
                self.result_signer is None or reply["ticket"] in self.replies
            ):
                reply = None  # cannot sign results, or a ticket used twice: none promised
            to = _agent_name(task.get("to"))
            what = _str(task, "task", required=True, limit=10_000)
            if not self._known(to):
                raise self._refuse(
                    sender, "delegate", f"no agent named {to!r} on this server", to=to
                )
            if not self._may(sender, to, "delegate"):
                raise self._refuse(sender, "delegate", f"{sender} may not delegate to {to}", to=to)
            size = self._check_size(what, task.get("input"))
            now = self.clock()
            expires_at = self._ttl(task)
            record = {
                "id": "task_" + secrets.token_hex(8),
                "from": sender,
                "to": to,
                "task": what,
                "input": task.get("input"),
                "status": "pending",
                "result": None,
                "note": None,
                "grant": None,
                "parent": None,
                "subtasks": [],
                "chain": [sender, to],
                "path": list(path),
                "depth_left": DEFAULT_DEPTH - 1,
                "created_at": now,
                "updated_at": now,
                "expires_at": expires_at,
                "history": [{"status": "pending", "at": now, "by": sender}],
            }
            record["root"] = record["id"]
            if reply is not None:
                record["reply"] = {"ticket": reply["ticket"]}
                self.replies[reply["ticket"]] = {
                    "task_id": record["id"],
                    "to": reply["to"],
                    "task_hash": reply["task_hash"],
                    "accept_until": float(reply["accept_until"]),
                    "seq": 0,
                    "acked": 0,
                    "final": False,
                    "out": [],
                }
                self._mark("replies", reply["ticket"])
            self._deliver(
                sender,
                to,
                "task",
                system=False,
                task_id=record["id"],
                body=what,
                expires_at=expires_at,
            )
            self.tasks[record["id"]] = record
            self._mark("tasks", record["id"])
            self.audit.record(
                "delegate", agent=sender, to=to, task_id=record["id"], path=list(path), bytes=size
            )
            out = {"task_id": record["id"], "status": "pending", "expires_at": expires_at}
            if reply is not None:
                out["reply"] = {"ticket": reply["ticket"], "accepted": True}
            return out

    def _post_result(self, task: dict) -> None:
        """A signed §9 result for the task's change, when it came with a reply ticket."""
        from zettelkasten_memory.adapters.smcp_federation import (
            MAX_RESULTS_KEPT,
            RESULT_STATUSES,
            result_message,
        )

        ticket = (task.get("reply") or {}).get("ticket")
        record = self.replies.get(ticket) if ticket else None
        if record is None or record["final"] or self.result_signer is None:
            return
        if task["status"] not in RESULT_STATUSES:
            return
        fields = dict(result=task["result"], note=task["note"])
        try:
            msg = result_message(
                ticket,
                record["task_hash"],
                self.node_id,
                record["to"],
                record["seq"] + 1,
                task["status"],
                issued_at=self.clock(),
                **fields,
            )
        except ValueError:  # too large: say so instead of the payload
            msg = result_message(
                ticket,
                record["task_hash"],
                self.node_id,
                record["to"],
                record["seq"] + 1,
                task["status"],
                note="the result is larger than a result message may be",
                issued_at=self.clock(),
            )
        signed = self.result_signer(msg)
        record["seq"], record["final"] = msg["seq"], msg["final"]
        record["out"].append(signed)
        if len(record["out"]) > MAX_RESULTS_KEPT:
            record["out"] = record["out"][-MAX_RESULTS_KEPT:]
        self._mark("replies", ticket)

    def result_poll(self, ticket: str, after: int, poller: str) -> dict:
        """The §9 results of ``ticket`` after ``after`` (acknowledging 1..after), for the node
        the ticket is addressed to only."""
        with self._txn():
            record = self.replies.get(ticket)
            if record is None or record["to"] != poller:
                raise HubError("no such reply ticket for this node")
            if after > record["acked"]:
                record["acked"] = min(int(after), record["seq"])
                record["out"] = [r for r in record["out"] if r["result"]["seq"] > record["acked"]]
                self._mark("replies", ticket)
            out = {
                "results": [r for r in record["out"] if r["result"]["seq"] > after],
                "task_id": record["task_id"],
                "final": record["final"],
            }
            if record["final"] and record["acked"] >= record["seq"]:
                del self.replies[ticket]  # the final result is acknowledged: done with
                self._mark("replies", ticket)
            return out

    def has_results(self, ticket: str, after: int) -> bool:
        with self._txn():
            record = self.replies.get(ticket)
            return record is None or record["final"] or record["seq"] > after

    def external_status(self, sender: str, task_id: Any) -> dict:
        with self._txn():
            self.expire()
            return self._view_task(self._task_for(sender, {"task_id": task_id}, "task_status"))


# -- tool descriptions (what discovery advertises) ----------------------------

HUB_TOOL_SPECS: dict[str, dict[str, Any]] = {
    "agent_register": {
        "description": (
            "Describe yourself to the other agents of this server: what you do and your "
            "skills. Your agent name comes from your key; you cannot choose it."
        ),
        "parameters": {
            "description": {"type": "string"},
            "skills": {"type": "array", "items": "string"},
            "metadata": {"type": "object"},
        },
    },
    "agent_list": {
        "description": (
            "The agents you can reach on this server: online now or when last seen, what "
            "they do, and whether you may message or delegate to them."
        ),
        "parameters": {
            "skill": {"type": "string", "description": "only agents with this skill (glob)"},
            "online_only": {"type": "boolean", "default": False},
        },
    },
    "agent_send": {
        "description": (
            "Send a message to another agent's inbox. It is kept until the recipient "
            "acknowledges it or it expires. reply_to: the id of a message you answer."
        ),
        "parameters": {
            "to": {"type": "string", "required": True},
            "body": {"type": "string", "required": True, "description": "text, or any JSON value"},
            "subject": {"type": "string"},
            "reply_to": {"type": "string"},
            "ttl_seconds": {"type": "number", "description": "default 7 days"},
        },
    },
    "agent_inbox": {
        "description": (
            "Your unacknowledged messages, oldest first: messages, new tasks (kind task) "
            "and updates on tasks you delegated (kind task_update). wait: seconds to wait "
            "for mail when there is none (at most 25). Acknowledge what you have handled."
        ),
        "parameters": {
            "limit": {"type": "integer", "default": 20},
            "wait": {"type": "number", "default": 0},
            "kind": {
                "type": "string",
                "description": "message | task | task_update | task_cancelled",
            },
        },
    },
    "agent_ack": {
        "description": "Acknowledge messages by id: they leave your inbox.",
        "parameters": {"message_ids": {"type": "array", "items": "string", "required": True}},
    },
    "agent_delegate": {
        "description": (
            "Hand a task to another agent; follow it with agent_task_status or your inbox. "
            "grant: memory tools the assignee may use on your memory for this task "
            "(memory_search, memory_get, memory_store, ...; never a delete): it passes "
            "task_id with the call. parent_task: delegate part of a task assigned to you; "
            "the sub-task gets at most what its parent has."
        ),
        "parameters": {
            "to": {"type": "string", "required": True},
            "task": {"type": "string", "required": True, "description": "what to do"},
            "input": {"type": "object"},
            "grant": {"type": "array", "items": "string"},
            "parent_task": {"type": "string"},
            "ttl_seconds": {"type": "number", "description": "default 7 days"},
            "max_depth": {
                "type": "integer",
                "description": "how many hops the chain may have (default 3, at most 8)",
            },
        },
    },
    "agent_task_update": {
        "description": (
            "Report on a task assigned to you: accepted, running (progress), done (with "
            "result), failed or rejected. The delegator is told."
        ),
        "parameters": {
            "task_id": {"type": "string", "required": True},
            "status": {"type": "string", "required": True},
            "result": {"type": "object", "description": "any JSON value"},
            "note": {"type": "string"},
        },
    },
    "agent_task_status": {
        "description": "A task you are part of (delegated, assigned, or up its chain).",
        "parameters": {"task_id": {"type": "string", "required": True}},
    },
    "agent_tasks": {
        "description": "Tasks assigned to you or delegated by you, newest first.",
        "parameters": {
            "role": {
                "type": "string",
                "default": "all",
                "description": "assigned | delegated | all",
            },
            "status": {"type": "string", "description": "a status, or active"},
            "limit": {"type": "integer", "default": 50},
        },
    },
    "agent_task_cancel": {
        "description": "Cancel a task you delegated (and what was delegated from it).",
        "parameters": {
            "task_id": {"type": "string", "required": True},
            "note": {"type": "string"},
        },
    },
    "agent_audit": {
        "description": "The hub's audit log, newest last (admin keys only).",
        "parameters": {
            "limit": {"type": "integer", "default": 50},
            "about": {"type": "string", "description": "only entries by or to this agent"},
        },
    },
}


def main(argv: list[str] | None = None) -> int:
    import argparse

    parser = argparse.ArgumentParser(prog="python -m zettelkasten_memory.adapters.smcp_hub")
    sub = parser.add_subparsers(dest="cmd", required=True)
    check = sub.add_parser("verify-audit", help="check an audit log's hash chain")
    check.add_argument("file")
    check.add_argument(
        "--against", metavar="COPY", help="the copy an audit sink kept: the file must hold it all"
    )
    args = parser.parse_args(argv)
    ok, n, why = verify_audit(args.file, args.against)
    if ok:
        print(f"intact: {n} entries" + (f"; {why}" if why else ""))
    else:
        print(f"BROKEN after {n} good entries: {why}")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
