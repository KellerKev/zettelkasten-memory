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
from typing import Any, Callable, Iterable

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
       "rules": [{"from": "@ops", "to": "*", "allow": ["message", "delegate"]},
                 {"from": "*", "to": "oncall", "allow": ["message"]}]}``

    A pattern is an agent name, a glob (``build-*``), or ``@group``. Agents of a
    federated node appear as ``node:<node id>/<user>``. A request is allowed when
    any rule allows it; with no policy at all (``HubPolicy(None)``) everything
    is. An agent may always message itself and answer whoever wrote to it (the
    hub checks that, not the policy)."""

    def __init__(self, spec: dict | None) -> None:
        self.open = spec is None
        self.groups: dict[str, set[str]] = {}
        self.rules: list[tuple[str, str, frozenset[str]]] = []
        if spec is None:
            return
        if not isinstance(spec, dict) or set(spec) - {"groups", "rules"}:
            raise ValueError("hub policy: an object with 'groups' and 'rules'")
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
    def from_setting(cls, value: str) -> "HubPolicy":
        """A policy from a setting: empty (open), inline JSON, or a JSON file path."""
        value = (value or "").strip()
        if not value:
            return cls(None)
        text = value if value.startswith("{") else Path(value).expanduser().read_text("utf-8")
        try:
            return cls(json.loads(text))
        except json.JSONDecodeError as exc:
            raise ValueError(f"hub policy is not valid JSON: {exc}") from None

    def _match(self, pattern: str, agent: str) -> bool:
        if pattern.startswith("@"):
            return agent in self.groups.get(pattern[1:], ())
        return fnmatch.fnmatchcase(agent, pattern)

    def allows(self, sender: str, recipient: str, kind: str) -> bool:
        if self.open or sender == recipient:
            return True
        return any(
            kind in allow and self._match(frm, sender) and self._match(to, recipient)
            for frm, to, allow in self.rules
        )


# -- audit --------------------------------------------------------------------


def _entry_hash(prev: str, entry: dict) -> str:
    body = json.dumps(entry, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256((prev + "\n" + body).encode()).hexdigest()


class AuditLog:
    """Append-only JSON lines, each carrying the hash of the one before: a line
    removed or changed breaks the chain from there on. Without a path the last
    ``keep`` entries are kept in memory only."""

    def __init__(self, path: str | os.PathLike | None = None, keep: int = 10_000) -> None:
        self.path = Path(path).expanduser() if path else None
        self._recent: deque[dict] = deque(maxlen=keep)
        self._lock = threading.Lock()
        self._seq, self._prev = 0, ""
        if self.path is not None and self.path.exists():
            last = None
            with self.path.open("rb") as fh:
                for line in fh:
                    if line.strip():
                        last = line
            if last is not None:
                entry = json.loads(last)
                self._seq, self._prev = int(entry["seq"]), str(entry["hash"])

    def record(self, event: str, **fields: Any) -> dict:
        with self._lock:
            entry = {
                "seq": self._seq + 1,
                "at": round(time.time(), 3),
                "event": event,
                **{k: v for k, v in fields.items() if v is not None},
                "prev": self._prev,
            }
            entry["hash"] = _entry_hash(self._prev, entry)
            if self.path is not None:
                self.path.parent.mkdir(parents=True, exist_ok=True)
                fd = os.open(self.path, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)
                with os.fdopen(fd, "a", encoding="utf-8") as fh:
                    fh.write(json.dumps(entry, sort_keys=True, ensure_ascii=False) + "\n")
            self._seq, self._prev = entry["seq"], entry["hash"]
            self._recent.append(entry)
        if event == "refused":
            logger.warning(
                "hub refused %s", {k: v for k, v in entry.items() if k not in ("prev", "hash")}
            )
        return entry

    def tail(self, limit: int = 50, agent: str | None = None) -> list[dict]:
        entries = list(self._recent)
        if self.path is not None and self.path.exists() and len(entries) < limit:
            with self.path.open(encoding="utf-8") as fh:
                entries = [json.loads(line) for line in fh if line.strip()]
        if agent:
            entries = [e for e in entries if agent in (e.get("agent"), e.get("to"))]
        return entries[-limit:]


def verify_audit(path: str | os.PathLike) -> tuple[bool, int, str]:
    """Check an audit file's chain: (intact, entries checked, what broke)."""
    prev, seq, n = "", 0, 0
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
    return True, n, ""


# -- the hub ------------------------------------------------------------------


class AgentHub:
    """Registry, mailboxes and delegated tasks for the agents of one server.

    Thread-safe; state is saved to ``state_path`` (atomic replace, encrypted with
    the memory key when ``encrypt`` says so) after every change. One server
    process owns the file."""

    def __init__(
        self,
        policy: HubPolicy | None = None,
        *,
        state_path: str | os.PathLike | None = None,
        encrypt: bool | str = "auto",
        audit: AuditLog | None = None,
        known_agents: Iterable[str] = (),
        max_bytes: int = 65_536,
        inbox_limit: int = 1_000,
        default_ttl: float = 7 * DAY,
        max_ttl: float = 30 * DAY,
        clock: Callable[[], float] = time.time,
    ) -> None:
        self.policy = policy or HubPolicy(None)
        self.state_path = Path(state_path).expanduser() if state_path else None
        self.encrypt = encrypt
        self.audit = audit or AuditLog(None)
        self.known = set(known_agents)
        self.max_bytes = max_bytes
        self.inbox_limit = inbox_limit
        self.default_ttl = min(default_ttl, max_ttl)
        self.max_ttl = max_ttl
        self.clock = clock
        self._lock = threading.RLock()
        self.profiles: dict[str, dict] = {}
        self.messages: dict[str, dict] = {}
        self.tasks: dict[str, dict] = {}
        # "recipient\nsender" -> until when the recipient may answer the sender
        self.contacts: dict[str, float] = {}
        self.online: dict[str, int] = {}
        self.last_seen: dict[str, float] = {}  # every agent that made a call, registered or not
        # called with an agent id whenever mail arrives for it (wakes a waiting inbox)
        self.on_deliver: Callable[[str], None] | None = None
        self._load()

    # -- state ----------------------------------------------------------------

    def _encrypting(self) -> bool:
        if self.encrypt is True:
            return True
        if self.encrypt == "auto":
            from zettelkasten_memory import crypto

            return crypto.key_configured()
        return False

    def _load(self) -> None:
        if self.state_path is None or not self.state_path.exists():
            return
        from zettelkasten_memory import crypto

        blob = self.state_path.read_bytes()
        if crypto.is_encrypted(blob):
            blob = crypto.decrypt_bytes(blob)
        elif self.encrypt is True:
            raise HubError(f"{self.state_path} is not encrypted, but encryption is required")
        state = json.loads(blob)
        if state.get("v") != 1:
            raise HubError(f"{self.state_path}: unknown hub state version {state.get('v')}")
        self.profiles = state.get("profiles", {})
        self.messages = state.get("messages", {})
        self.tasks = state.get("tasks", {})
        self.contacts = state.get("contacts", {})
        self.last_seen = state.get("last_seen", {})

    def _save(self) -> None:
        if self.state_path is None:
            return
        from zettelkasten_memory import crypto
        from zettelkasten_memory.storelock import atomic_write

        blob = json.dumps(
            {
                "v": 1,
                "profiles": self.profiles,
                "messages": self.messages,
                "tasks": self.tasks,
                "contacts": self.contacts,
                "last_seen": self.last_seen,
            },
            ensure_ascii=False,
        ).encode()
        if self._encrypting():
            blob = crypto.encrypt_bytes(blob)
        atomic_write(self.state_path, blob)
        try:
            os.chmod(self.state_path, 0o600)
        except OSError:  # pragma: no cover - e.g. a filesystem without modes
            pass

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
        """Drop expired mail, expire overdue tasks, forget finished ones; returns how
        many things changed."""
        with self._lock:
            now, changed = self.clock(), 0
            for mid in [m for m, msg in self.messages.items() if msg["expires_at"] <= now]:
                del self.messages[mid]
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
                changed += 1
            for key in [k for k, until in self.contacts.items() if until <= now]:
                del self.contacts[key]
                changed += 1
            if changed:
                self._save()
            return changed

    # -- presence ---------------------------------------------------------------

    def connected(self, agent: str) -> None:
        with self._lock:
            self.online[agent] = self.online.get(agent, 0) + 1
            self._touch(agent)

    def disconnected(self, agent: str) -> None:
        with self._lock:
            left = self.online.get(agent, 0) - 1
            if left > 0:
                self.online[agent] = left
            else:
                self.online.pop(agent, None)
            self._touch(agent)

    def seen(self, agent: str) -> None:
        """The agent made a call (kept in memory; saved with the next change)."""
        with self._lock:
            self._touch(agent)

    def _touch(self, agent: str) -> None:
        self.last_seen[agent] = self.clock()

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
        # whoever got mail may answer its sender for as long as that mail could be read
        key = f"{to}\n{sender}"
        self.contacts[key] = max(self.contacts.get(key, 0.0), now + self.max_ttl)
        if self.on_deliver is not None:
            try:
                self.on_deliver(to)
            except Exception:  # noqa: BLE001 - a failed wake-up only delays delivery
                logger.exception("waking %s's inbox failed", to)
        return msg

    def _may(self, sender: str, to: str, kind: str) -> bool:
        if self.policy.allows(sender, to, kind):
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
        self.expire()
        with self._lock:
            self._touch(agent)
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
        self._save()
        self.audit.record("register", agent=agent, skills=len(skills), first=first or None)
        return self._view_agent(agent)

    def _view_agent(self, agent: str) -> dict:
        profile = self.profiles.get(agent, {})
        return {
            "agent": agent,
            "online": agent in self.online,
            "last_seen": self.last_seen.get(agent),
            "registered": agent in self.profiles,
            "description": profile.get("description", ""),
            "skills": profile.get("skills", []),
            "metadata": profile.get("metadata", {}),
        }

    def list_agents(self, agent: str, params: dict) -> dict:
        skill = _str(params, "skill")
        online_only = bool(params.get("online_only", False))
        names = self.known | set(self.profiles) | set(self.online)
        visible = [
            n
            for n in sorted(names)
            if n == agent or self._may(agent, n, "message") or self._may(agent, n, "delegate")
        ]
        agents = []
        for name in visible:
            view = self._view_agent(name)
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
        self._save()
        self.audit.record("send", agent=agent, to=to, id=msg["id"], bytes=size)
        return {"message_id": msg["id"], "expires_at": msg["expires_at"]}

    def pending(self, agent: str) -> int:
        with self._lock:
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
            msg.setdefault("delivered_at", now)
            out.append({k: v for k, v in msg.items() if k != "to"} | {"new": first})
        if any(m["new"] for m in out):
            self._save()
        return {"messages": out, "more": max(0, len(mine) - limit)}

    def ack(self, agent: str, params: dict) -> dict:
        ids = _strs(params, "message_ids", limit=500) or []
        gone = [i for i in ids if self.messages.get(i, {}).get("to") == agent]
        for mid in gone:
            del self.messages[mid]
        if gone:
            self._save()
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
        if parent_id:
            self.tasks[parent_id]["subtasks"].append(task["id"])
        self._save()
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
        self._save()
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
        self._save()
        return self._view_task(task)

    def audit_tail(self, agent: str, params: dict, admin: bool) -> dict:
        if not admin:
            raise self._refuse(agent, "audit", "only an admin key reads the audit log")
        limit = max(1, min(int(_num(params, "limit", 50)), 1_000))
        return {"entries": self.audit.tail(limit, _str(params, "about"))}

    # -- memory grants ----------------------------------------------------------

    def grant_namespace(self, agent: str, task_id: Any, tool: str) -> str:
        """The namespace ``agent`` may use ``tool`` on for ``task_id``; raises HubError."""
        self.expire()
        with self._lock:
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

    def external_delegate(self, sender: str, task: dict, path: list[str]) -> dict:
        """A task forwarded by a federated node (verified by the server) for a local
        agent. ``sender`` is ``node:<node>/<user>``; no memory is granted."""
        self.expire()
        with self._lock:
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
            self._save()
            self.audit.record(
                "delegate", agent=sender, to=to, task_id=record["id"], path=list(path), bytes=size
            )
            return {"task_id": record["id"], "status": "pending", "expires_at": expires_at}

    def external_status(self, sender: str, task_id: Any) -> dict:
        self.expire()
        with self._lock:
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
    args = parser.parse_args(argv)
    ok, n, why = verify_audit(args.file)
    print(f"intact: {n} entries" if ok else f"BROKEN after {n} good entries: {why}")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
