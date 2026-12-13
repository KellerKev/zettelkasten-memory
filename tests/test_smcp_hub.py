"""The agent hub: registry and presence, mailboxes, delegated tasks and their chains,
memory grants, policy and audit; then the same through a real SMCP server, and
forwarded federation tasks that actually run."""

from __future__ import annotations

import asyncio
import json
import time

import pytest

from zettelkasten_memory.adapters.smcp_hub import (
    AgentHub,
    AuditLog,
    HubError,
    HubPolicy,
    main as hub_main,
    verify_audit,
)


class Clock:
    def __init__(self) -> None:
        self.now = 1_000_000.0

    def __call__(self) -> float:
        return self.now


def _hub(tmp_path=None, policy=None, **kw) -> AgentHub:
    kw.setdefault("known_agents", {"alice", "bob", "carol", "dave"})
    kw.setdefault("clock", Clock())
    if tmp_path is not None:
        kw.setdefault("state_path", tmp_path / "hub.state")
        kw.setdefault("audit", AuditLog(tmp_path / "audit.jsonl"))
    return AgentHub(HubPolicy(policy) if policy is not None else None, **kw)


def _ids(inbox) -> list[str]:
    return [m["id"] for m in inbox["messages"]]


# -- registry and presence ------------------------------------------------------------


def test_register_list_and_presence():
    hub = _hub()
    hub.call(
        "alice", "agent_register", {"description": "writes reports", "skills": ["writing", "sql"]}
    )
    hub.connected("alice")
    listed = {a["agent"]: a for a in hub.call("bob", "agent_list", {})["agents"]}
    assert set(listed) == {"alice", "bob", "carol", "dave"}
    assert listed["alice"]["online"] and listed["alice"]["skills"] == ["writing", "sql"]
    assert not listed["carol"]["online"] and not listed["carol"]["registered"]
    assert [a["agent"] for a in hub.call("bob", "agent_list", {"skill": "SQL"})["agents"]] == [
        "alice"
    ]
    hub.connected("alice")
    hub.disconnected("alice")
    assert hub.call("bob", "agent_list", {"online_only": True})["agents"][0]["agent"] == "alice"
    hub.disconnected("alice")
    assert hub.call("bob", "agent_list", {"online_only": True})["agents"] == []
    assert hub.last_seen["alice"] == hub.clock()
    hub.call("carol", "agent_inbox", {})  # never registered, still seen
    assert {a["agent"]: a for a in hub.call("bob", "agent_list", {})["agents"]}["carol"][
        "last_seen"
    ]


# -- mailboxes ------------------------------------------------------------------------


def test_send_inbox_ack_and_persistence(tmp_path, monkeypatch):
    monkeypatch.setenv("ZETTEL_MEMORY_KEY", "ab" * 32)
    hub = _hub(tmp_path)
    sent = hub.call(
        "alice", "agent_send", {"to": "bob", "body": "the build is red", "subject": "ci"}
    )
    inbox = hub.call("bob", "agent_inbox", {})
    assert _ids(inbox) == [sent["message_id"]]
    msg = inbox["messages"][0]
    assert msg["from"] == "alice" and msg["body"] == "the build is red" and msg["new"]
    assert hub.call("bob", "agent_inbox", {})["messages"][0]["new"] is False
    assert hub.call("carol", "agent_inbox", {})["messages"] == []

    # survives a restart, encrypted with the memory key
    from zettelkasten_memory import crypto

    assert crypto.is_encrypted((tmp_path / "hub.state").read_bytes())
    assert b"build is red" not in (tmp_path / "hub.state").read_bytes()
    again = _hub(tmp_path)
    assert _ids(again.call("bob", "agent_inbox", {})) == [sent["message_id"]]
    assert again.call("bob", "agent_ack", {"message_ids": [sent["message_id"], "msg_x"]}) == {
        "acked": 1,
        "unknown": 1,
    }
    assert again.call("bob", "agent_inbox", {})["messages"] == []
    # somebody else's message cannot be acknowledged away
    other = again.call("alice", "agent_send", {"to": "bob", "body": "x"})
    assert again.call("carol", "agent_ack", {"message_ids": [other["message_id"]]})["acked"] == 0


def test_mail_expires_and_limits_hold():
    clock = Clock()
    hub = _hub(clock=clock, inbox_limit=2, max_bytes=200)
    hub.call("alice", "agent_send", {"to": "bob", "body": "short-lived", "ttl_seconds": 60})
    hub.call("alice", "agent_send", {"to": "bob", "body": "kept"})
    with pytest.raises(HubError, match="inbox is full"):
        hub.call("carol", "agent_send", {"to": "bob", "body": "third"})
    clock.now += 61
    assert [m["body"] for m in hub.call("bob", "agent_inbox", {})["messages"]] == ["kept"]
    with pytest.raises(HubError, match="too large"):
        hub.call("alice", "agent_send", {"to": "carol", "body": "x" * 500})
    with pytest.raises(HubError, match="no agent named"):
        hub.call("alice", "agent_send", {"to": "mallory", "body": "hi"})
    with pytest.raises(HubError, match="agent name"):
        hub.call("alice", "agent_send", {"to": "../etc", "body": "hi"})


# -- policy ---------------------------------------------------------------------------


POLICY = {
    "groups": {"ops": ["alice", "bob"]},
    "rules": [
        {"from": "@ops", "to": "@ops", "allow": ["message", "delegate"]},
        {"from": "*", "to": "alice", "allow": ["message"]},
    ],
}


def test_policy_decides_who_may_contact_whom():
    hub = _hub(policy=POLICY)
    hub.call("alice", "agent_send", {"to": "bob", "body": "ok"})
    hub.call("alice", "agent_delegate", {"to": "bob", "task": "deploy"})
    hub.call("carol", "agent_send", {"to": "alice", "body": "question"})
    with pytest.raises(HubError, match="may not delegate"):
        hub.call("carol", "agent_delegate", {"to": "alice", "task": "x"})
    with pytest.raises(HubError, match="may not message"):
        hub.call("carol", "agent_send", {"to": "bob", "body": "x"})
    with pytest.raises(HubError, match="may not message"):
        hub.call("bob", "agent_send", {"to": "carol", "body": "x"})
    # whoever wrote may be answered
    hub.call("alice", "agent_send", {"to": "carol", "body": "answer"})
    # carol sees only whom she may reach
    seen = {a["agent"]: a for a in hub.call("carol", "agent_list", {})["agents"]}
    assert set(seen) == {"alice", "carol"}
    assert seen["alice"]["may_message"] and not seen["alice"]["may_delegate"]


def test_policy_settings_are_checked(tmp_path):
    assert HubPolicy.from_setting("").open
    inline = HubPolicy.from_setting(json.dumps(POLICY))
    assert inline.allows("alice", "bob", "delegate") and not inline.allows(
        "carol", "bob", "message"
    )
    path = tmp_path / "policy.json"
    path.write_text(json.dumps(POLICY))
    assert HubPolicy.from_setting(str(path)).allows("dave", "alice", "message")
    for bad in (
        {"rules": [{"from": "a", "to": "b", "allow": ["delete"]}]},
        {"rules": [{"from": "@nobody", "to": "b", "allow": ["message"]}]},
        {"rules": [{"from": "a", "to": "b"}]},
        {"rule": []},
    ):
        with pytest.raises(ValueError):
            HubPolicy(bad)
    with pytest.raises(ValueError, match="JSON"):
        HubPolicy.from_setting("{not json")


# -- delegation -----------------------------------------------------------------------


def test_a_task_from_delegation_to_done():
    hub = _hub()
    task = hub.call(
        "alice",
        "agent_delegate",
        {"to": "bob", "task": "summarise the incident", "input": {"ticket": 42}},
    )
    tid = task["id"]
    assert task["status"] == "pending" and task["chain"] == ["alice", "bob"]
    new = hub.call("bob", "agent_inbox", {"kind": "task"})["messages"][0]
    assert new["task_id"] == tid and new["body"] == "summarise the incident"
    with pytest.raises(HubError, match="only the assignee"):
        hub.call("alice", "agent_task_update", {"task_id": tid, "status": "done"})
    hub.call("bob", "agent_task_update", {"task_id": tid, "status": "accepted"})
    hub.call("bob", "agent_task_update", {"task_id": tid, "status": "running", "note": "half way"})
    done = hub.call(
        "bob",
        "agent_task_update",
        {"task_id": tid, "status": "done", "result": {"summary": "disk full"}},
    )
    assert done["status"] == "done" and done["result"] == {"summary": "disk full"}
    assert [h["status"] for h in done["history"]] == ["pending", "accepted", "running", "done"]
    with pytest.raises(HubError, match="cannot become"):
        hub.call("bob", "agent_task_update", {"task_id": tid, "status": "running"})
    updates = hub.call("alice", "agent_inbox", {"kind": "task_update"})["messages"]
    assert [u["body"]["status"] for u in updates] == ["accepted", "running", "done"]
    assert updates[-1]["body"]["result"] == {"summary": "disk full"}
    assert hub.call("alice", "agent_tasks", {"role": "delegated"})["tasks"][0]["status"] == "done"
    assert hub.call("bob", "agent_tasks", {"role": "assigned", "status": "active"})["tasks"] == []
    with pytest.raises(HubError, match="no task"):
        hub.call("carol", "agent_task_status", {"task_id": tid})
    with pytest.raises(HubError, match="itself"):
        hub.call("alice", "agent_delegate", {"to": "alice", "task": "x"})


def test_chains_only_narrow_and_cancel_cascades():
    clock = Clock()
    hub = _hub(clock=clock)
    root = hub.call(
        "alice",
        "agent_delegate",
        {
            "to": "bob",
            "task": "research",
            "grant": ["memory_search", "memory_store"],
            "max_depth": 2,
            "ttl_seconds": 3600,
        },
        namespace="team-a",
    )
    sub = hub.call(
        "bob",
        "agent_delegate",
        {
            "to": "carol",
            "task": "find the logs",
            "parent_task": root["id"],
            "grant": ["memory_search"],
            "ttl_seconds": 99_999,
        },
    )
    assert sub["chain"] == ["alice", "bob", "carol"] and sub["depth_left"] == 0
    assert sub["grant"] == {"namespace": "team-a", "tools": ["memory_search"]}
    assert sub["expires_at"] == root["expires_at"]  # never outlives its parent
    assert sub["root"] == root["id"]
    with pytest.raises(HubError, match="only what its parent has"):
        hub.call(
            "bob",
            "agent_delegate",
            {"to": "dave", "task": "x", "parent_task": root["id"], "grant": ["memory_get"]},
        )
    with pytest.raises(HubError, match="budget"):
        hub.call("carol", "agent_delegate", {"to": "dave", "task": "x", "parent_task": sub["id"]})
    with pytest.raises(HubError, match="loop"):
        hub.call("bob", "agent_delegate", {"to": "alice", "task": "x", "parent_task": root["id"]})
    with pytest.raises(HubError, match="not a task assigned to you"):
        hub.call("dave", "agent_delegate", {"to": "carol", "task": "x", "parent_task": root["id"]})
    with pytest.raises(HubError, match="never a delete"):
        hub.call(
            "alice",
            "agent_delegate",
            {"to": "bob", "task": "x", "grant": ["memory_delete"]},
            namespace="team-a",
        )
    # everybody up the chain follows the sub-task; nobody else does
    seen = hub.call("alice", "agent_task_status", {"task_id": root["id"]})
    assert seen["subtask_status"] == {sub["id"]: "pending"}
    assert hub.call("alice", "agent_task_status", {"task_id": sub["id"]})["status"] == "pending"
    with pytest.raises(HubError, match="assignee rejects"):
        hub.call("bob", "agent_task_cancel", {"task_id": root["id"]})
    hub.call("alice", "agent_task_cancel", {"task_id": root["id"], "note": "no longer needed"})
    assert hub.tasks[sub["id"]]["status"] == "cancelled"
    kinds = [m["kind"] for m in hub.call("carol", "agent_inbox", {})["messages"]]
    assert kinds == ["task", "task_cancelled"]
    assert any(
        m["kind"] == "task_update" and m["task_id"] == sub["id"]
        for m in hub.call("bob", "agent_inbox", {})["messages"]
    )


def test_overdue_tasks_expire_and_tell_the_delegator():
    clock = Clock()
    hub = _hub(clock=clock)
    task = hub.call("alice", "agent_delegate", {"to": "bob", "task": "x", "ttl_seconds": 10})
    clock.now += 11
    assert hub.expire() >= 1
    assert hub.tasks[task["id"]]["status"] == "expired"
    update = hub.call("alice", "agent_inbox", {"kind": "task_update"})["messages"][0]
    assert update["body"]["status"] == "expired"


def test_grants_hold_only_while_the_task_is_open():
    hub = _hub()
    task = hub.call(
        "alice",
        "agent_delegate",
        {"to": "bob", "task": "x", "grant": ["memory_search"]},
        namespace="team-a",
    )
    assert hub.grant_namespace("bob", task["id"], "memory_search") == "team-a"
    with pytest.raises(HubError, match="does not grant memory_store"):
        hub.grant_namespace("bob", task["id"], "memory_store")
    with pytest.raises(HubError, match="no task"):
        hub.grant_namespace("carol", task["id"], "memory_search")
    hub.call("bob", "agent_task_update", {"task_id": task["id"], "status": "done"})
    with pytest.raises(HubError, match="is done"):
        hub.grant_namespace("bob", task["id"], "memory_search")


# -- audit ----------------------------------------------------------------------------


def test_audit_is_chained_and_keeps_no_bodies(tmp_path, capsys):
    hub = _hub(tmp_path)
    hub.call("alice", "agent_send", {"to": "bob", "body": "the vault code is 1234"})
    task = hub.call("alice", "agent_delegate", {"to": "bob", "task": "rotate the secret"})
    hub.call("bob", "agent_task_update", {"task_id": task["id"], "status": "done"})
    with pytest.raises(HubError):
        hub.call("carol", "agent_task_status", {"task_id": task["id"]})
    log = tmp_path / "audit.jsonl"
    text = log.read_text()
    assert "1234" not in text and "rotate the secret" not in text
    events = [json.loads(line)["event"] for line in text.splitlines()]
    assert events == ["send", "delegate", "task_update", "refused"]
    assert verify_audit(log) == (True, 4, "")
    with pytest.raises(HubError, match="admin"):
        hub.call("alice", "agent_audit", {})
    assert len(hub.call("alice", "agent_audit", {"about": "carol"}, admin=True)["entries"]) == 1
    # a restarted log continues the chain
    AuditLog(log).record("register", agent="dave")
    assert verify_audit(log)[0]
    lines = log.read_text().splitlines()
    tampered = json.loads(lines[1])
    tampered["to"] = "carol"
    log.write_text("\n".join([lines[0], json.dumps(tampered), *lines[2:]]) + "\n")
    ok, good, why = verify_audit(log)
    assert not ok and good == 1 and "changed" in why
    assert hub_main(["verify-audit", str(log)]) == 1
    assert "BROKEN" in capsys.readouterr().out


# -- through a real server --------------------------------------------------------------

pytest.importorskip("cryptography")
pytest.importorskip("jwt")
pytest.importorskip("websockets")

from zettelkasten_memory.adapters.smcp_client import SMCPClient, SMCPError  # noqa: E402
from zettelkasten_memory.adapters.smcp_server import (  # noqa: E402
    SMCPServerConfig,
    ZettelSMCPServer,
)
from zettelkasten_memory.core import ZettelMemory  # noqa: E402
from tests.test_smcp_client import _pin, running  # noqa: E402

KEYS = {"key-a": "team-a", "key-b": "team-b", "key-adm": "ops"}


def _server(tmp_path, **cfg) -> ZettelSMCPServer:
    settings = {
        "secret_key": "",
        "v4_only": True,
        "api_keys": dict(KEYS),
        "jwt_secret": "j" * 32,
        "identity_key": str(tmp_path / "server.key"),
        "admin_keys": frozenset({"key-adm"}),
        "hub_enabled": True,
        "agents": {"key-a": "alice", "key-b": "bob"},
        # alice and bob are in different namespaces: these tests let them meet
        "hub_policy": "open",
    }
    config = SMCPServerConfig(**{**settings, **cfg})
    return ZettelSMCPServer(ZettelMemory(), config, str(tmp_path / "memory.bin"), encrypt=False)


def test_two_agents_delegate_with_a_memory_grant(tmp_path):
    srv = _server(tmp_path)
    with running(srv) as port:
        url = f"ws://127.0.0.1:{port}"

        async def go():
            async with (
                SMCPClient(url, "key-a", server_key=_pin(srv)) as a,
                SMCPClient(url, "key-b", server_key=_pin(srv)) as b,
            ):
                tools = await b.tools()
                await a.call("agent_register", description="owns the runbooks", skills=["ops"])
                listed = {x["agent"]: x for x in (await b.call("agent_list"))["agents"]}
                await a.call(
                    "memory_store", content="the payments runbook says: restart the queue first"
                )
                task = await a.call(
                    "agent_delegate",
                    to="bob",
                    task="check the payments runbook",
                    grant=["memory_search", "memory_store"],
                )
                tid = task["id"]
                assert (await b.call("agent_inbox", kind="task"))["messages"][0]["task_id"] == tid
                own = await b.call("memory_search", query="payments runbook")
                granted = await b.call("memory_search", query="payments runbook", task_id=tid)
                stored = await b.call(
                    "memory_store", content="checked: the runbook is current", task_id=tid
                )
                with pytest.raises(SMCPError, match="does not grant memory_delete|not found"):
                    await b.call("memory_delete", memory_id=stored["id"], task_id=tid)
                with pytest.raises(SMCPError, match="no task"):
                    await a.call("memory_search", query="x", task_id=tid)  # not a's to use
                await b.call(
                    "agent_task_update", task_id=tid, status="done", result={"current": True}
                )
                with pytest.raises(SMCPError, match="is done"):
                    await b.call("memory_search", query="payments", task_id=tid)
                update = (await a.call("agent_inbox", kind="task_update"))["messages"][0]
                mine = await a.call("memory_search", query="runbook is current")
                async with SMCPClient(url, "key-adm", server_key=_pin(srv)) as adm:
                    audit = await adm.call("agent_audit")
                return tools, listed, own, granted, stored, update, mine, audit

        tools, listed, own, granted, stored, update, mine, audit = asyncio.run(go())
    assert "agent_delegate" in tools and "task_id" in tools["memory_search"]["parameters"]
    assert "task_id" not in tools["memory_delete"]["parameters"]
    assert listed["alice"]["online"] and listed["alice"]["skills"] == ["ops"]
    assert "restart the queue" not in json.dumps(own)
    assert "restart the queue" in json.dumps(granted)
    assert update["body"]["result"] == {"current": True}
    assert "runbook is current" in json.dumps(mine)  # bob's finding is in alice's memory
    found = srv.memory.get(stored["id"], namespace="team-a")
    assert found is not None and found.recorded_by.startswith("bob for task_")
    assert srv.memory.get(stored["id"], namespace="team-b") is None
    assert {"delegate", "grant_used", "task_update"} <= {e["event"] for e in audit["entries"]}


def test_an_inbox_waits_for_mail(tmp_path):
    srv = _server(tmp_path)
    with running(srv) as port:
        url = f"ws://127.0.0.1:{port}"

        async def go():
            async with (
                SMCPClient(url, "key-a", server_key=_pin(srv)) as a,
                SMCPClient(url, "key-b", server_key=_pin(srv)) as b,
            ):

                async def later():
                    await asyncio.sleep(0.5)
                    await a.call("agent_send", to="bob", body="wake up")

                start = time.monotonic()
                sender = asyncio.ensure_future(later())
                got = await b.call("agent_inbox", wait=10)
                waited = time.monotonic() - start
                await sender
                start = time.monotonic()
                empty = await b.call("agent_inbox", kind="task", wait=0.3)
                return got, waited, empty, time.monotonic() - start

        got, waited, empty, idle = asyncio.run(go())
    assert [m["body"] for m in got["messages"]] == ["wake up"]
    assert 0.4 < waited < 5
    assert empty["messages"] == [] and idle >= 0.3


def test_hub_off_by_default_and_state_survives_restart(tmp_path):
    off = _server(tmp_path, hub_enabled=False)
    with running(off) as port:

        async def go():
            async with SMCPClient(f"ws://127.0.0.1:{port}", "key-a", server_key=_pin(off)) as a:
                tools = await a.tools()
                with pytest.raises(SMCPError, match="no agent hub"):
                    await a.call("agent_list")
                with pytest.raises(SMCPError, match="no agent hub"):
                    await a.call("memory_search", query="x", task_id="task_1")
                return tools

        tools = asyncio.run(go())
    assert not any(name.startswith("agent_") for name in tools)
    assert "task_id" not in tools["memory_search"]["parameters"]

    srv = _server(tmp_path)
    with running(srv) as port:

        async def send():
            async with SMCPClient(f"ws://127.0.0.1:{port}", "key-a", server_key=_pin(srv)) as a:
                await a.call("agent_send", to="bob", body="see you after the restart")

        asyncio.run(send())
    assert (tmp_path / "memory.bin.hub").exists() and (
        tmp_path / "memory.bin.hub.audit.jsonl"
    ).exists()
    again = _server(tmp_path)
    with running(again) as port:

        async def read():
            async with SMCPClient(f"ws://127.0.0.1:{port}", "key-b", server_key=_pin(again)) as b:
                return await b.call("agent_inbox")

        assert asyncio.run(read())["messages"][0]["body"] == "see you after the restart"


def test_config_from_env(tmp_path):
    env = {
        "ZETTEL_SMCP_V4_ONLY": "1",
        "ZETTEL_SMCP_IDENTITY_KEY": str(tmp_path / "k"),
        "ZETTEL_SMCP_API_KEYS": "key-a=team-a,key-b=team-b",
        "ZETTEL_SMCP_JWT_SECRET": "j" * 32,
        "ZETTEL_SMCP_HUB": "1",
        "ZETTEL_SMCP_AGENTS": "key-a=alice",
        "ZETTEL_SMCP_HUB_POLICY": json.dumps(POLICY),
        "ZETTEL_SMCP_FEDERATION_USERS": "alice@example.com=team-a",
    }
    cfg = SMCPServerConfig.from_env(env)
    assert cfg.hub_enabled and cfg.agents == {"key-a": "alice"}
    assert cfg.federation_users == {"alice@example.com": "team-a"}
    with pytest.raises(SystemExit, match="HUB_POLICY"):
        SMCPServerConfig.from_env({**env, "ZETTEL_SMCP_HUB_POLICY": '{"rules": [{"from": "a"}]}'})
    with pytest.raises(SystemExit, match="not an API key"):
        SMCPServerConfig.from_env({**env, "ZETTEL_SMCP_AGENTS": "key-x=alice"})
    with pytest.raises(SystemExit, match="AGENTS"):
        SMCPServerConfig.from_env({**env, "ZETTEL_SMCP_AGENTS": "key-a=../alice"})


# -- federation: forwarded tasks run ---------------------------------------------------------

from zettelkasten_memory.adapters import smcp_federation as fed  # noqa: E402
from tests.test_smcp_delegation import SECRET, _invoke, _issuer, _token  # noqa: E402


def test_forwarded_tasks_run_with_a_verified_token(tmp_path):
    priv, pub = _issuer()
    srv = _server(
        tmp_path,
        federation_enabled=True,
        federation_hmac_secret=SECRET,
        federation_issuer_pem=pub.decode(),
        federation_users={"alice": "team-a"},
    )
    srv.memory.add("the on-call phone is in the drawer", namespace="team-a")
    invoke = _invoke(srv._new_fed_receiver())
    node = srv.config.node_id

    async def go():
        tok = _token(priv)
        found = await fed.forward_request(
            invoke,
            "nodeA",
            node,
            {
                "type": "memory",
                "tool": "memory_search",
                "parameters": {"query": "on-call phone", "namespace": "team-b"},
            },
            tok,
            hmac_secret=SECRET,
        )
        with pytest.raises(PermissionError, match="may use"):
            await fed.forward_request(
                invoke,
                "nodeA",
                node,
                {"type": "memory", "tool": "memory_clear", "parameters": {"confirm": True}},
                tok,
                hmac_secret=SECRET,
            )
        with pytest.raises(PermissionError, match="no namespace"):
            await fed.forward_request(
                invoke,
                "nodeA",
                node,
                {"type": "memory", "tool": "memory_stats"},
                _token(priv, user="eve"),
                hmac_secret=SECRET,
            )
        # narrowed to storage tasks: a memory task is outside the scope
        with pytest.raises(PermissionError, match="lacks permission"):
            await fed.forward_request(
                invoke,
                "nodeA",
                node,
                {"type": "memory", "tool": "memory_stats"},
                tok,
                hmac_secret=SECRET,
                scope={"permissions": ["task:storage"]},
            )
        handed = await fed.forward_request(
            invoke,
            "nodeA",
            node,
            {"type": "agent", "to": "bob", "task": "page the on-call"},
            tok,
            hmac_secret=SECRET,
        )
        tid = handed["result"]["task_id"]
        srv.hub.call(
            "bob", "agent_task_update", {"task_id": tid, "status": "done", "result": "paged"}
        )
        status = await fed.forward_request(
            invoke, "nodeA", node, {"type": "agent_status", "task_id": tid}, tok, hmac_secret=SECRET
        )
        with pytest.raises(Exception, match="no task"):
            await fed.forward_request(
                invoke,
                "nodeA",
                node,
                {"type": "agent_status", "task_id": tid},
                _token(priv, user="eve"),
                hmac_secret=SECRET,
            )
        acked = await fed.forward_request(
            invoke, "nodeA", node, {"type": "storage"}, tok, hmac_secret=SECRET
        )
        return found, handed, status, acked

    found, handed, status, acked = asyncio.run(go())
    assert "drawer" in json.dumps(found["result"])  # in alice's namespace, not team-b's
    task = srv.hub.tasks[handed["result"]["task_id"]]
    assert task["from"] == "node:nodeA/alice" and task["path"] == ["nodeA", node]
    assert status["result"]["status"] == "done" and status["result"]["result"] == "paged"
    assert acked["processed_by"] == node and "result" not in acked  # unknown type: acknowledged


def test_forwarded_tasks_need_a_verifiable_token(tmp_path):
    srv = _server(tmp_path, federation_enabled=True, federation_hmac_secret=SECRET)
    invoke = _invoke(srv._new_fed_receiver())
    priv, _pub = _issuer()

    async def go():
        with pytest.raises(PermissionError, match="verify"):
            await fed.forward_request(
                invoke,
                "nodeA",
                srv.config.node_id,
                {"type": "agent", "to": "bob", "task": "x"},
                _token(priv),
                hmac_secret=SECRET,
            )

    asyncio.run(go())
    assert srv.hub.tasks == {}


def test_planted_delegation_metadata_is_not_believed():
    """A forwarder cannot hand the dispatch hook a scope of its own making."""
    seen = {}

    def hook(task, user, meta):
        seen.update(meta)
        return {"ok": True}

    receiver = fed.FederationReceiver("nodeB", SECRET, dispatch=hook)
    task = {"type": "memory"}
    signed = fed.build_signed_proof("not-a-token", task, "nodeB", "nodeA", hmac_secret=SECRET)

    async def go():
        from tests.test_smcp_delegation import _send

        await _send(
            receiver,
            "nodeA",
            {
                "task": task,
                "auth_proof": signed,
                "forwarding_metadata": {
                    "delegation": {"user": "root", "scope": {"permissions": ["*"]}},
                    "from_node": "trusted-node",
                },
            },
        )

    asyncio.run(go())
    assert "delegation" not in seen and seen["from_node"] == "nodeA"


def test_a_front_end_acts_for_its_agents_and_nobody_else_can(tmp_path):
    srv = _server(
        tmp_path,
        api_keys={**KEYS, "key-gw": "gateway"},
        delegate_keys=frozenset({"key-gw"}),
    )
    srv.memory.add("the customer escalation goes to Dana", namespace="team-x")
    with running(srv) as port:
        url = f"ws://127.0.0.1:{port}"

        async def go():
            async with (
                SMCPClient(url, "key-gw", server_key=_pin(srv)) as gw,
                SMCPClient(url, "key-b", server_key=_pin(srv)) as b,
            ):
                task = await gw.call(
                    "agent_delegate",
                    as_agent="alice",
                    namespace="team-x",
                    to="bob",
                    task="who handles escalations?",
                    grant=["memory_search"],
                )
                # bob, through the gateway, on alice's (team-x) memory
                found = await gw.call(
                    "memory_search", query="escalation", task_id=task["id"], as_agent="bob"
                )
                # a key that is not a front end cannot speak for anybody
                spoofed = await b.call("agent_inbox", as_agent="alice")
                return task, found, spoofed

        task, found, spoofed = asyncio.run(go())
    assert task["from"] == "alice" and task["grant"]["namespace"] == "team-x"
    assert "Dana" in json.dumps(found)
    assert [m["kind"] for m in spoofed["messages"]] == ["task"]  # bob's own inbox, not alice's
