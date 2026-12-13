"""The hub without its earlier limits: several processes on one hub, a journal instead of
rewriting everything, concurrent requests on one session, tenants kept apart by default,
an audit copy off the host, and federated senders that wait instead of polling."""

from __future__ import annotations

import asyncio
import base64
import json
import os
import socket
import subprocess
import sys
import textwrap
import threading
import time
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

pytest.importorskip("cryptography")

from zettelkasten_memory.adapters import smcp_hub  # noqa: E402
from zettelkasten_memory.adapters.smcp_hub import (  # noqa: E402
    AgentHub,
    AuditLog,
    AuditSink,
    HubError,
    HubPolicy,
    verify_audit,
)

KEY = base64.b64encode(b"k" * 32).decode()


class Clock:
    def __init__(self, t: float = 1_000_000.0) -> None:
        self.t = t

    def __call__(self) -> float:
        return self.t


def _hub(path, **kw) -> AgentHub:
    kw.setdefault("known_agents", {"alice", "bob", "carol"})
    return AgentHub(None, state_path=path, **kw)


# -- one hub, several processes -------------------------------------------------------------


def test_two_hubs_on_one_state_see_each_other(tmp_path, monkeypatch):
    monkeypatch.setenv("ZETTEL_MEMORY_KEY", KEY)
    path = tmp_path / "hub"
    one, two = _hub(path), _hub(path)
    woke = []
    two.on_deliver = woke.append
    sent = one.call("alice", "agent_send", {"to": "bob", "body": "from process one"})
    got = two.call("bob", "agent_inbox", {})
    assert [m["body"] for m in got["messages"]] == ["from process one"]
    two.call("bob", "agent_ack", {"message_ids": [sent["message_id"]]})
    assert one.call("bob", "agent_inbox", {})["messages"] == []

    task = one.call("alice", "agent_delegate", {"to": "bob", "task": "check"})
    two.call("bob", "agent_task_update", {"task_id": task["id"], "status": "done", "result": 1})
    assert one.call("alice", "agent_task_status", {"task_id": task["id"]})["status"] == "done"

    # a process notices the other's mail without being called (what wakes a waiting inbox)
    one.call("carol", "agent_send", {"to": "bob", "body": "ping"})
    assert two.poll() and "bob" in woke
    assert not two.poll()  # nothing new: nothing read

    # presence is the union of both processes' connections
    one.connected("alice")
    assert "alice" in two.online() and "alice" in one.online()
    one.close()
    two.poll()
    assert "alice" not in two.online()

    # neither file holds anything readable
    for name in ("hub", "hub.journal"):
        raw = (tmp_path / name).read_bytes()
        assert b"from process one" not in raw and b"ping" not in raw and b"bob" not in raw


def test_a_process_that_died_is_no_presence(tmp_path):
    clock = Clock()
    path = tmp_path / "hub"
    gone, alive = _hub(path, clock=clock), _hub(path, clock=clock)
    gone.connected("alice")  # and then the process is killed: no close()
    alive.poll()
    assert "alice" in alive.online()
    clock.t += smcp_hub.PRESENCE_STALE + 1
    alive.flush()
    assert "alice" not in alive.online()
    alive.expire()
    assert gone.proc not in alive.procs and not alive.presence


def test_the_journal_is_compacted_and_survives_a_torn_write(tmp_path, monkeypatch):
    monkeypatch.setenv("ZETTEL_MEMORY_KEY", KEY)
    monkeypatch.setattr(smcp_hub, "COMPACT_RECORDS", 5)
    path = tmp_path / "hub"
    one, two = _hub(path, inbox_limit=0), _hub(path, inbox_limit=0)
    for i in range(12):
        (one if i % 2 else two).call("alice", "agent_send", {"to": "bob", "body": f"m{i}"})
    assert one._nrec < 5 and two._nrec < 5  # folded into snapshots along the way
    assert len(_hub(path).call("bob", "agent_inbox", {"limit": 50})["messages"]) == 12

    # a crash in the middle of an append leaves half a line: it is ignored, then cut off
    with open(f"{path}.journal", "ab") as fh:
        fh.write(b'{"n": 99, "e": "half')
    three = _hub(path, inbox_limit=0)
    three.call("alice", "agent_send", {"to": "bob", "body": "after the crash"})
    bodies = [m["body"] for m in _hub(path).call("bob", "agent_inbox", {"limit": 50})["messages"]]
    assert len(bodies) == 13 and bodies[-1] == "after the crash"


def test_a_moved_or_altered_record_is_refused(tmp_path, monkeypatch):
    monkeypatch.setenv("ZETTEL_MEMORY_KEY", KEY)
    path = tmp_path / "hub"
    hub = _hub(path)
    hub.call("alice", "agent_send", {"to": "bob", "body": "one"})
    hub.call("alice", "agent_send", {"to": "bob", "body": "two"})
    lines = (tmp_path / "hub.journal").read_bytes().splitlines(keepends=True)
    header, records = lines[0], lines[1:]
    swapped = [json.loads(r) for r in records]
    swapped[-1]["e"], swapped[-2]["e"] = swapped[-2]["e"], swapped[-1]["e"]
    (tmp_path / "hub.journal").write_bytes(
        header + b"".join(json.dumps(r).encode() + b"\n" for r in swapped)
    )
    with pytest.raises(HubError, match="altered or moved"):
        _hub(path)


def test_an_older_state_file_is_upgraded(tmp_path, monkeypatch):
    path = tmp_path / "hub"
    old = {
        "v": 1,
        "profiles": {"alice": {"description": "runbooks", "skills": [], "metadata": {}}},
        "messages": {},
        "tasks": {},
        "contacts": {},
        "last_seen": {},
    }
    path.write_text(json.dumps(old))
    monkeypatch.setenv("ZETTEL_MEMORY_KEY", KEY)
    hub = _hub(path)
    assert hub.profiles["alice"]["description"] == "runbooks"
    assert (
        path.read_bytes()[:4] == b"ZMEM"
        and json.loads((tmp_path / "hub.journal").read_text().splitlines()[0])["v"] == 2
    )


WORKER = textwrap.dedent("""
    import sys
    from zettelkasten_memory.adapters.smcp_hub import AgentHub, AuditLog
    path, audit, me, n = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4])
    hub = AgentHub(None, state_path=path, audit=AuditLog(audit), known_agents={"sink", me},
                   inbox_limit=0)
    for i in range(n):
        hub.call(me, "agent_send", {"to": "sink", "body": f"{me}-{i}"})
    hub.close()
    """)


def test_processes_writing_at_once_lose_nothing(tmp_path):
    env = {**os.environ, "ZETTEL_MEMORY_KEY": KEY}
    script = tmp_path / "worker.py"
    script.write_text(WORKER)
    state, audit = tmp_path / "hub", tmp_path / "audit.jsonl"
    procs = [
        subprocess.Popen(
            [sys.executable, str(script), str(state), str(audit), f"w{i}", "40"], env=env
        )
        for i in range(4)
    ]
    assert all(p.wait(120) == 0 for p in procs)
    os.environ["ZETTEL_MEMORY_KEY"] = KEY
    try:
        hub = AgentHub(None, state_path=state, known_agents={"sink"}, inbox_limit=0)
        got = hub.call("sink", "agent_inbox", {"limit": 200})["messages"]
    finally:
        del os.environ["ZETTEL_MEMORY_KEY"]
    assert sorted(m["body"] for m in got) == sorted(
        f"w{i}-{j}" for i in range(4) for j in range(40)
    )
    ok, n, why = verify_audit(audit)
    assert ok, why
    assert n == 160


# -- the audit log: several writers, a copy off the host --------------------------------------

AUDITOR = textwrap.dedent("""
    import sys
    from zettelkasten_memory.adapters.smcp_hub import AuditLog
    log = AuditLog(sys.argv[1])
    for i in range(int(sys.argv[3])):
        log.record("federated_memory", agent=sys.argv[2], n=i)
    """)


def test_processes_auditing_at_once_keep_one_chain(tmp_path):
    script, audit = tmp_path / "auditor.py", tmp_path / "audit.jsonl"
    script.write_text(AUDITOR)
    procs = [
        subprocess.Popen([sys.executable, str(script), str(audit), f"p{i}", "150"])
        for i in range(4)
    ]
    assert all(p.wait(120) == 0 for p in procs)
    assert verify_audit(audit) == (True, 600, "")


def test_two_writers_keep_one_chain(tmp_path):
    path = tmp_path / "audit.jsonl"
    one, two = AuditLog(path), AuditLog(path)
    for i in range(10):
        (one if i % 3 else two).record("send", agent="alice", n=i)
    assert verify_audit(path) == (True, 10, "")
    assert [e["n"] for e in one.tail(5)] == [5, 6, 7, 8, 9]  # the file, both writers' entries


def _rewrite_from(path, k: int) -> None:
    """What an attacker with write access does: replace entry k on and re-chain."""
    entries = [json.loads(l) for l in path.read_text().splitlines()]
    prev = entries[k - 2]["hash"] if k > 1 else ""
    out = entries[: k - 1]
    for e in entries[k - 1 :]:
        e = {key: v for key, v in e.items() if key != "hash"}
        e["prev"] = prev
        if e.get("event") == "send":
            e["to"] = "mallory"
        e["hash"] = smcp_hub._entry_hash(prev, e)
        prev = e["hash"]
        out.append(e)
    path.write_text("".join(json.dumps(e, sort_keys=True) + "\n" for e in out))


def test_a_copy_off_the_host_finds_a_rewritten_log(tmp_path, capsys):
    path, copy = tmp_path / "audit.jsonl", tmp_path / "worm" / "copy.jsonl"
    log = AuditLog(path, sink=AuditSink(f"file:{copy}"))
    for i in range(6):
        log.record("send", agent="alice", to="bob", n=i)
    log.close()
    assert verify_audit(path, copy)[0]
    _rewrite_from(path, 3)
    assert verify_audit(path)[0]  # the chain alone cannot tell
    ok, _n, why = verify_audit(path, copy)
    assert not ok and "entry 3 differs" in why
    assert smcp_hub.main(["verify-audit", str(path), "--against", str(copy)]) == 1
    assert "rewritten" in capsys.readouterr().out
    # cut short: the copy has entries the log no longer does
    path.write_text("".join(copy.read_text().splitlines(keepends=True)[:4]))
    ok, _n, why = verify_audit(path, copy)
    assert not ok and "missing here" in why


def test_the_copy_can_go_to_syslog_or_https(tmp_path):
    udp = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    udp.bind(("127.0.0.1", 0))
    udp.settimeout(5)
    posted: list[bytes] = []

    class Collector(BaseHTTPRequestHandler):
        def do_POST(self):  # noqa: N802
            posted.append(self.rfile.read(int(self.headers["Content-Length"])))
            assert self.headers["Authorization"] == "Bearer t0ken"
            self.send_response(204)
            self.end_headers()

        def log_message(self, *a):  # quiet
            pass

    http = HTTPServer(("127.0.0.1", 0), Collector)
    threading.Thread(target=http.serve_forever, daemon=True).start()
    try:
        path = tmp_path / "audit.jsonl"
        syslog = AuditSink(f"syslog://127.0.0.1:{udp.getsockname()[1]}")
        https = AuditSink(f"http://127.0.0.1:{http.server_port}/ingest", token="t0ken")
        one, two = AuditLog(path, sink=syslog), AuditLog(path, sink=https)
        for i in range(3):
            one.record("send", agent="alice", n=i)
            two.record("ack", agent="bob", n=i)
        one.close()
        two.close()
        lines = [udp.recv(65_535).decode() for _ in range(3)]
    finally:
        http.shutdown()
        udp.close()
    (tmp_path / "syslog.txt").write_text("\n".join(lines) + "\n")
    (tmp_path / "posted.jsonl").write_bytes(b"".join(posted))
    assert all("zettel-hub-audit: {" in line for line in lines)
    assert verify_audit(path, tmp_path / "syslog.txt") == (True, 6, "3 entries match the copy")
    assert verify_audit(path, tmp_path / "posted.jsonl")[0]


# -- tenants apart by default -----------------------------------------------------------------


def test_same_namespace_policy():
    hub = AgentHub(
        HubPolicy.from_setting("", "same-namespace"),
        agent_namespaces={"alice": {"team-a"}, "carol": {"team-a"}, "bob": {"team-b"}},
        federated_namespaces={"ann@example.com": "team-a"},
    )
    names = {a["agent"] for a in hub.call("alice", "agent_list", {})["agents"]}
    assert names == {"alice", "carol"}  # bob's name is not even shown
    hub.call("alice", "agent_send", {"to": "carol", "body": "hi"})
    with pytest.raises(HubError, match="may not message"):
        hub.call("alice", "agent_send", {"to": "bob", "body": "hi"})
    hub.external_delegate("node:n1/ann@example.com", {"to": "alice", "task": "x"}, ["n1"])
    with pytest.raises(HubError, match="may not delegate"):
        hub.external_delegate("node:n1/ann@example.com", {"to": "bob", "task": "x"}, ["n1"])
    with pytest.raises(HubError, match="may not delegate"):
        hub.external_delegate("node:n1/unmapped", {"to": "alice", "task": "x"}, ["n1"])
    # a front end's agents belong to the namespaces it called for them from
    hub.call("dave", "agent_register", {"description": "a gateway user"}, namespace="team-b")
    hub.call("dave", "agent_send", {"to": "bob", "body": "hi"})
    with pytest.raises(HubError, match="may not message"):
        hub.call("dave", "agent_send", {"to": "alice", "body": "hi"})
    # rules widen it where a policy says so
    both = HubPolicy(
        {"same_namespace": True, "rules": [{"from": "alice", "to": "bob", "allow": ["message"]}]}
    )
    assert both.allows("alice", "bob", "message") and not both.allows("bob", "alice", "message")
    # a policy of rules only: sharing a namespace alone opens nothing
    strict = AgentHub(
        HubPolicy({"rules": [{"from": "alice", "to": "bob", "allow": ["message"]}]}),
        agent_namespaces={"alice": {"team-a"}, "carol": {"team-a"}, "bob": {"team-b"}},
    )
    strict.call("alice", "agent_send", {"to": "bob", "body": "allowed by the rule"})
    with pytest.raises(HubError, match="may not message"):
        strict.call("alice", "agent_send", {"to": "carol", "body": "same namespace, no rule"})
    assert HubPolicy.from_setting("same-namespace").same_namespace
    assert HubPolicy.from_setting("open").open


# -- through the server: tenants, concurrency, other processes, waiting senders ---------------

pytest.importorskip("jwt")
pytest.importorskip("websockets")

from zettelkasten_memory.adapters import smcp_federation as fed  # noqa: E402
from zettelkasten_memory.adapters.smcp_client import SMCPClient, SMCPError  # noqa: E402
from zettelkasten_memory.adapters.smcp_server import (  # noqa: E402
    SMCPServerConfig,
    ZettelSMCPServer,
)
from zettelkasten_memory.core import ZettelMemory  # noqa: E402
from tests.test_smcp_client import _pin  # noqa: E402
from tests.test_smcp_delegation import SECRET, _issuer, _token  # noqa: E402

KEYS = {"key-a": "team-a", "key-c": "team-a", "key-b": "team-b"}


def _config(tmp_path, **cfg) -> SMCPServerConfig:
    settings = {
        "secret_key": "",
        "v4_only": True,
        "api_keys": dict(KEYS),
        "jwt_secret": "j" * 32,
        "identity_key": str(tmp_path / "server.key"),
        "hub_enabled": True,
        "agents": {"key-a": "alice", "key-c": "carol", "key-b": "bob"},
    }
    return SMCPServerConfig(**{**settings, **cfg})


def _server(tmp_path, **cfg) -> ZettelSMCPServer:
    return ZettelSMCPServer(
        ZettelMemory(), _config(tmp_path, **cfg), str(tmp_path / "memory.bin"), encrypt=False
    )


@contextmanager
def serving(*servers: ZettelSMCPServer):
    """Run servers in one thread each, with the loop that notices other processes' writes."""
    from websockets.asyncio.server import serve

    ports, stops = [], []
    for server in servers:
        loop = asyncio.new_event_loop()
        started = threading.Event()
        holder = {}

        async def start(server=server, holder=holder, started=started):
            holder["srv"] = await serve(
                server._connection, "127.0.0.1", 0, process_request=server._process_request
            )
            holder["watch"] = asyncio.ensure_future(server._watch_loop(0.05))
            started.set()

        thread = threading.Thread(
            target=lambda loop=loop, start=start: (
                loop.run_until_complete(start()),
                loop.run_forever(),
            ),
            daemon=True,
        )
        thread.start()
        started.wait(10)
        ports.append(holder["srv"].sockets[0].getsockname()[1])

        def stop(loop=loop, holder=holder, thread=thread):
            async def down():
                holder["watch"].cancel()
                holder["srv"].close()
                await holder["srv"].wait_closed()

            asyncio.run_coroutine_threadsafe(down(), loop).result(30)
            loop.call_soon_threadsafe(loop.stop)
            thread.join(10)

        stops.append(stop)
    try:
        yield ports
    finally:
        for stop in stops:
            stop()


def test_several_namespaces_keep_their_agents_apart_by_default(tmp_path):
    srv = _server(tmp_path)
    with serving(srv) as (port,):
        url = f"ws://127.0.0.1:{port}"

        async def go():
            async with SMCPClient(url, "key-a", server_key=_pin(srv)) as a:
                listed = await a.call("agent_list")
                await a.call("agent_send", to="carol", body="same team")
                with pytest.raises(SMCPError, match="may not message bob"):
                    await a.call("agent_send", to="bob", body="other team")
                return listed

        listed = asyncio.run(go())
    assert {x["agent"] for x in listed["agents"]} == {"alice", "carol"}


def test_one_session_runs_requests_side_by_side(tmp_path):
    srv = _server(tmp_path, hub_policy="open")
    srv.memory.add("the deploy window is Friday", namespace="team-b")
    with serving(srv) as (port,):
        url = f"ws://127.0.0.1:{port}"

        async def go():
            async with (
                SMCPClient(url, "key-a", server_key=_pin(srv)) as a,
                SMCPClient(url, "key-b", server_key=_pin(srv)) as b,
            ):
                start = time.monotonic()
                inbox = asyncio.ensure_future(b.call("agent_inbox", wait=10))
                await asyncio.sleep(0.2)
                # the same session searches while its inbox waits
                hits = await asyncio.gather(
                    *(b.call("memory_search", query="deploy window") for _ in range(5))
                )
                searched = time.monotonic() - start
                assert not inbox.done()
                await a.call("agent_send", to="bob", body="your turn")
                mail = await inbox
                return hits, searched, mail, time.monotonic() - start

        hits, searched, mail, total = asyncio.run(go())
    assert all("Friday" in json.dumps(h) for h in hits) and searched < 3
    assert [m["body"] for m in mail["messages"]] == ["your turn"] and total < 8


def test_two_server_processes_share_one_hub(tmp_path, monkeypatch):
    monkeypatch.setenv("ZETTEL_MEMORY_KEY", KEY)
    config = _config(tmp_path, hub_policy="open")
    one = ZettelSMCPServer(ZettelMemory(), config, str(tmp_path / "memory.bin"))
    two = ZettelSMCPServer(ZettelMemory(), config, str(tmp_path / "memory.bin"))
    with serving(one, two) as (p1, p2):

        async def go():
            async with (
                SMCPClient(f"ws://127.0.0.1:{p1}", "key-a", server_key=_pin(one)) as a,
                SMCPClient(f"ws://127.0.0.1:{p2}", "key-b", server_key=_pin(two)) as b,
            ):
                listed = {x["agent"]: x for x in (await a.call("agent_list"))["agents"]}
                await a.call("memory_store", content="the runbook is in the wiki")

                async def later():
                    await asyncio.sleep(0.3)
                    return await a.call(
                        "agent_delegate", to="bob", task="read the runbook", grant=["memory_search"]
                    )

                start = time.monotonic()
                delegated = asyncio.ensure_future(later())
                got = await b.call("agent_inbox", wait=10)  # waits on the other process
                woke = time.monotonic() - start
                task = await delegated
                found = await b.call("memory_search", query="runbook", task_id=task["id"])
                await b.call("agent_task_update", task_id=task["id"], status="done", result="ok")
                status = await a.call("agent_task_status", task_id=task["id"])
                return listed, got, woke, found, status

        listed, got, woke, found, status = asyncio.run(go())
    assert listed["bob"]["online"]  # connected to the other process
    assert got["messages"][0]["kind"] == "task" and woke < 3
    assert "wiki" in json.dumps(found)
    assert status["status"] == "done"
    assert (tmp_path / "memory.bin.hub").read_bytes()[:4] == b"ZMEM"


def test_a_federated_sender_waits_for_the_result(tmp_path):
    priv, pub = _issuer()
    srv = _server(
        tmp_path,
        hub_policy="open",
        federation_enabled=True,
        federation_hmac_secret=SECRET,
        federation_issuer_pem=pub.decode(),
    )
    with serving(srv) as (port,):
        url = f"ws://127.0.0.1:{port}"

        async def go():
            async with (
                SMCPClient(url, "key-a", server_key=_pin(srv)) as peer,
                SMCPClient(url, "key-b", server_key=_pin(srv)) as b,
            ):

                async def invoke(tool, **params):
                    return await peer.call_tool(tool, params)

                async def bob_works():
                    msg = (await b.call("agent_inbox", kind="task", wait=10))["messages"][0]
                    await asyncio.sleep(0.3)
                    await b.call("agent_task_update", task_id=msg["task_id"], status="running")
                    await asyncio.sleep(0.3)
                    await b.call(
                        "agent_task_update", task_id=msg["task_id"], status="done", result="paged"
                    )

                worker = asyncio.ensure_future(bob_works())
                start = time.monotonic()
                done = await fed.forward_request(
                    invoke,
                    "nodeA",
                    srv.config.node_id,
                    {"type": "agent", "to": "bob", "task": "page the on-call", "wait": 10},
                    _token(priv),
                    hmac_secret=SECRET,
                )
                took = time.monotonic() - start
                await worker
                tid = done["result"]["task_id"]
                # waiting for a change that does not come: answered when the time is up
                start = time.monotonic()
                same = await fed.forward_request(
                    invoke,
                    "nodeA",
                    srv.config.node_id,
                    {"type": "agent_status", "task_id": tid, "wait": 0.5},
                    _token(priv),
                    hmac_secret=SECRET,
                )
                return done, took, same, time.monotonic() - start

        done, took, same, idle = asyncio.run(go())
    assert done["result"]["status"] == "done" and done["result"]["result"] == "paged"
    assert 0.5 < took < 5  # it waited past "running" for the end
    assert same["result"]["status"] == "done" and idle < 2  # finished already: no wait


def test_a_proof_is_used_up_on_every_process(tmp_path):
    nonces = str(tmp_path / "memory.bin.fednonces")
    one, two = fed.SharedNonces(nonces), fed.SharedNonces(nonces)
    now = time.time()
    assert one.claim("n-1", now + 60, now)
    assert not two.claim("n-1", now + 60, now)
    assert two.claim("n-2", now + 60, now)
    v1 = fed.ProofValidator("nodeB", SECRET, seen_nonces=fed.SharedNonces(nonces))
    v2 = fed.ProofValidator("nodeB", SECRET, seen_nonces=fed.SharedNonces(nonces))
    signed = fed.build_signed_proof("tok", {"type": "x"}, "nodeB", "nodeA", hmac_secret=SECRET)
    v1.verify(signed, "nodeA")
    with pytest.raises(ValueError, match="replay"):
        v2.verify(signed, "nodeA")
