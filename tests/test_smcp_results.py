"""Results back to the sender (SMCP A2A §9): a hub task forwarded with a reply ticket sends
every change back as a signed result, which the sender fetches with federated_result_poll.
Checked against the cross-language vectors and over a real server."""

from __future__ import annotations

import asyncio
import hashlib
import hmac
import json
import time
from pathlib import Path

import pytest

pytest.importorskip("cryptography")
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
from tests.test_smcp_delegation import SECRET, _issuer, _send, _token  # noqa: E402
from tests.test_smcp_hub_shared import serving  # noqa: E402

VECTORS = json.loads((Path(__file__).parent / "federation_conformance_vectors.json").read_text())


# -- the vectors ---------------------------------------------------------------------------------


def test_the_result_vectors():
    r = VECTORS["result"]
    assert fed.reply_tip(r["reply"]) == r["reply_tip"]
    assert fed._canonical_json(r["proof"]) == r["proof_canonical"]
    assert fed.hmac_sign_proof(r["hmac_secret"], r["proof_canonical"]) == r["proof_signature"]
    for item in r["results"]:
        signed = item["signed"]
        again = fed.sign_result(signed["result"], hmac_secret=r["hmac_secret"])
        assert fed._canonical_json(signed["result"]) == item["canonical"]
        assert again["signature"] == signed["signature"]


def test_the_result_cases():
    r = VECTORS["result"]
    by_seq = {i["signed"]["result"]["seq"]: i["signed"] for i in r["results"]}

    def inbox():
        box = fed.ResultInbox(r["sender"], fed.ProofValidator(r["sender"], r["hmac_secret"]))
        box.issue(r["worker"], r["task_hash"], r["reply"])
        return box

    assert [m["seq"] for m in inbox().accept(list(by_seq.values()), now=r["now"])] == [1, 2]
    for case in r["cases"]:
        box = inbox()
        box.accept([by_seq[s] for s in case["accepted"]], now=r["now"])
        if case["expect"] == "drop":
            assert box.accept([case["signed"]], now=r["now"]) == [], case["why"]
        else:
            with pytest.raises(ValueError):
                box.accept([case["signed"]], now=r["now"])


# -- through a real server -----------------------------------------------------------------------

KEYS = {"key-peer": "peers", "key-bob": "team-a"}


def _server(tmp_path, **cfg):
    priv, pub = cfg.pop("issuer")
    settings = dict(
        secret_key="",
        v4_only=True,
        api_keys=dict(KEYS),
        jwt_secret="j" * 32,
        identity_key=str(tmp_path / "server.key"),
        hub_enabled=True,
        agents={"key-peer": "nodeA-gateway", "key-bob": "bob"},
        federation_enabled=True,
        federation_hmac_secret=SECRET,
        federation_issuer_pem=pub.decode(),
        federation_users={"alice": "team-a"},
    )
    config = SMCPServerConfig(**{**settings, **cfg})
    return ZettelSMCPServer(ZettelMemory(), config, str(tmp_path / "memory.bin"), encrypt=False)


def _rsa():
    from cryptography.hazmat.primitives import serialization
    from cryptography.hazmat.primitives.asymmetric import rsa

    key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    priv = key.private_bytes(
        serialization.Encoding.PEM,
        serialization.PrivateFormat.PKCS8,
        serialization.NoEncryption(),
    ).decode()
    pub = (
        key.public_key()
        .public_bytes(serialization.Encoding.PEM, serialization.PublicFormat.SubjectPublicKeyInfo)
        .decode()
    )
    return priv, pub


@pytest.mark.parametrize("signing", ["HS256", "PS256"])
def test_a_forwarded_task_reports_back_until_it_is_done(tmp_path, signing):
    issuer = _issuer()
    node_priv, node_pub = _rsa()
    srv = _server(
        tmp_path,
        issuer=issuer,
        federation_private_pem=node_priv if signing == "PS256" else "",
    )
    node = srv.config.node_id
    validator = fed.ProofValidator("nodeA", SECRET)
    if signing == "PS256":
        validator.register_peer_public_key(node, node_pub)
    results = fed.ResultInbox("nodeA", validator)

    with serving(srv) as (port,):
        url = f"ws://127.0.0.1:{port}"

        async def go():
            async with (
                SMCPClient(url, "key-peer", server_key=_pin(srv)) as peer,
                SMCPClient(url, "key-bob", server_key=_pin(srv)) as bob,
            ):

                async def invoke(tool, **params):
                    return await peer.call_tool(tool, params)

                assert "federated_result_poll" in await peer.tools()
                task = {"type": "agent", "to": "bob", "task": "restart the queue"}
                reply = fed.new_reply("nodeA")
                ack = await fed.forward_request(
                    invoke, "nodeA", node, task, _token(issuer[0]), hmac_secret=SECRET, reply=reply
                )
                ticket = ack["reply"]["ticket"]
                results.issue(
                    node,
                    hashlib.sha256(json.dumps(task, sort_keys=True).encode()).hexdigest(),
                    reply,
                )
                nothing = await fed.poll_results(invoke, "nodeA", node, ticket)

                async def work():
                    msg = (await bob.call("agent_inbox", kind="task", wait=10))["messages"][0]
                    await asyncio.sleep(0.3)
                    await bob.call("agent_task_update", task_id=msg["task_id"], status="running")
                    await asyncio.sleep(0.3)
                    await bob.call(
                        "agent_task_update", task_id=msg["task_id"], status="done", result="ok"
                    )

                worker = asyncio.ensure_future(work())
                start = time.monotonic()
                got = results.accept(
                    await fed.poll_results(invoke, "nodeA", node, ticket, wait=10), node
                )
                waited = time.monotonic() - start
                await worker
                rest = results.accept(
                    await fed.poll_results(
                        invoke, "nodeA", node, ticket, after=results.after(ticket), wait=10
                    ),
                    node,
                )
                # acknowledged up to the final one: the ticket is done with
                await fed.poll_results(invoke, "nodeA", node, ticket, after=results.after(ticket))
                return ack, nothing, got, waited, rest

        ack, nothing, got, waited, rest = asyncio.run(go())
    assert ack["reply"]["accepted"] and nothing == []
    assert [m["status"] for m in got] == ["running"] and 0.2 < waited < 5
    assert [m["status"] for m in rest] == ["done"] and rest[0]["result"] == "ok"
    assert results.tickets[ack["reply"]["ticket"]]["final"]
    assert {m["from"] for m in got + rest} == {node}
    assert srv.hub.replies == {}  # the final result was acknowledged: forgotten at once


def test_only_the_sender_polls_and_the_ticket_is_bound_to_the_proof(tmp_path):
    issuer = _issuer()
    srv = _server(tmp_path, issuer=issuer)
    node = srv.config.node_id
    receiver = srv._new_fed_receiver()

    async def go():
        from tests.test_smcp_delegation import _invoke

        invoke = _invoke(receiver)
        reply = fed.new_reply("nodeA")
        ack = await fed.forward_request(
            invoke,
            "nodeA",
            node,
            {"type": "agent", "to": "bob", "task": "x"},
            _token(issuer[0]),
            hmac_secret=SECRET,
            reply=reply,
        )
        # another node polling the ticket: it was not sent there
        with pytest.raises(Exception, match="no such reply ticket"):
            srv.hub.result_poll(ack["reply"]["ticket"], 0, "nodeC")
        # a ticket swapped under a valid proof, and a tip without a ticket
        task = {"type": "agent", "to": "bob", "task": "y"}
        other = fed.new_reply("nodeA")
        proof = fed.build_signed_proof(
            _token(issuer[0]),
            task,
            node,
            "nodeA",
            hmac_secret=SECRET,
            reply_tip=fed.reply_tip(reply),
        )
        base = {"task": task, "auth_proof": proof, "forwarding_metadata": {}}
        with pytest.raises(ValueError, match="reply_tip"):
            await _send(receiver, "nodeA", {**base, "reply": other})
        proof2 = fed.build_signed_proof(
            _token(issuer[0]),
            task,
            node,
            "nodeA",
            hmac_secret=SECRET,
            reply_tip=fed.reply_tip(reply),
        )
        with pytest.raises(ValueError, match="no reply ticket"):
            await _send(
                receiver, "nodeA", {"task": task, "auth_proof": proof2, "forwarding_metadata": {}}
            )
        # a memory task finishes in its answer: no ticket is accepted for it
        mem = await fed.forward_request(
            invoke,
            "nodeA",
            node,
            {"type": "memory", "tool": "memory_stats"},
            _token(issuer[0]),
            hmac_secret=SECRET,
            reply=fed.new_reply("nodeA"),
        )
        return ack, mem

    ack, mem = asyncio.run(go())
    assert ack["reply"]["accepted"] and "reply" not in mem


def test_results_survive_a_restart(tmp_path):
    issuer = _issuer()
    srv = _server(tmp_path, issuer=issuer)
    node = srv.config.node_id
    receiver = srv._new_fed_receiver()

    async def go():
        from tests.test_smcp_delegation import _invoke

        reply = fed.new_reply("nodeA")
        ack = await fed.forward_request(
            _invoke(receiver),
            "nodeA",
            node,
            {"type": "agent", "to": "bob", "task": "z"},
            _token(issuer[0]),
            hmac_secret=SECRET,
            reply=reply,
        )
        return ack

    ack = asyncio.run(go())
    srv.hub.call(
        "bob", "agent_task_update", {"task_id": ack["result"]["task_id"], "status": "done"}
    )
    again = _server(tmp_path, issuer=issuer)
    got = again.hub.result_poll(ack["reply"]["ticket"], 0, "nodeA")
    assert [r["result"]["status"] for r in got["results"]] == ["done"]


# -- results pushed to this node (federated_result, §9.4) ----------------------------------------


def _result(ticket, task_hash, seq, status, *, frm="nodeB", to="nodeA", secret=SECRET, **kw):
    msg = fed.result_message(ticket, task_hash, frm, to, seq, status, **kw)
    return fed.sign_result(msg, hmac_secret=secret)


def test_a_push_is_taken_up_to_the_first_bad_result():
    box = fed.ResultInbox("nodeA", fed.ProofValidator("nodeA", SECRET))
    reply = fed.new_reply("nodeA", modes=("pull", "push"))
    t = reply["ticket"]
    box.issue("nodeB", "h" * 64, reply)
    one, two = _result(t, "h" * 64, 1, "accepted"), _result(t, "h" * 64, 2, "running")
    forged = _result(t, "h" * 64, 3, "done", secret="not-the-secret")
    assert box.accept_push([one, two, forged], "nodeB") == 2  # 3 is not accepted, 1 and 2 are
    assert box.accept_push([one, two], "nodeB") == 2           # a resend: acknowledged again
    with pytest.raises(ValueError):
        box.accept_push([forged], "nodeB")                      # nothing new and a bad one
    with pytest.raises(ValueError, match="where 3 belongs"):
        box.accept_push([_result(t, "h" * 64, 4, "done")], "nodeB")
    with pytest.raises(ValueError, match="not from the node"):
        box.accept_push([_result(t, "h" * 64, 3, "done")], "nodeC")
    other = fed.new_reply("nodeA")
    box.issue("nodeB", "g" * 64, other)
    with pytest.raises(ValueError, match="one ticket"):
        box.accept_push([_result(t, "h" * 64, 3, "done"),
                         _result(other["ticket"], "g" * 64, 1, "done")], "nodeB")
    assert box.accept_push([_result(t, "h" * 64, 3, "done", result="ok")], "nodeB") == 3
    assert box.tickets[t]["final"] and [m["seq"] for m in box.tickets[t]["results"]] == [1, 2, 3]


def test_an_inbox_forgets_expired_tickets_and_caps_open_ones():
    box = fed.ResultInbox("nodeA", fed.ProofValidator("nodeA", SECRET), max_open=2)
    first = fed.new_reply("nodeA", accept_until=time.time() + 10)
    box.issue("nodeB", "h" * 64, first)
    box.issue("nodeB", "h" * 64, fed.new_reply("nodeA"))
    with pytest.raises(ValueError, match="open already"):
        box.issue("nodeB", "h" * 64, fed.new_reply("nodeA"))
    box.issue("nodeC", "h" * 64, fed.new_reply("nodeA"))  # the cap is per worker
    box.issue("nodeB", "h" * 64, fed.new_reply("nodeA"), now=time.time() + 100)
    assert first["ticket"] not in box.tickets


def test_forward_request_issues_the_ticket_and_forgets_it_when_the_call_fails():
    box = fed.ResultInbox("nodeA", fed.ProofValidator("nodeA", SECRET))
    issuer = _issuer()

    async def failing(tool, **params):
        if tool == "federated_key_exchange":
            _, pub = fed.initiator_ecdh_start()
            return {"peer_pub_hex": pub}
        assert len(box.tickets) == 1  # issued before the request left
        raise ConnectionError("gone")

    with pytest.raises(ConnectionError):
        asyncio.run(fed.forward_request(failing, "nodeA", "nodeB", {"type": "agent", "to": "x"},
                                        _token(issuer[0]), hmac_secret=SECRET, inbox=box))
    assert box.tickets == {}


def test_a_worker_pushes_results_back_to_the_node_that_forwarded(tmp_path):
    """Zettel A forwards a hub task to zettel B with a push ticket from its own inbox; B's
    signed results are pushed back to A over a connection to A, which checks and keeps them."""
    issuer = _issuer()
    a = _server(tmp_path / "a", issuer=issuer, node_id="nodeA")
    b = _server(tmp_path / "b", issuer=issuer, node_id="nodeB")
    seen = {}

    with serving(a, b) as (port_a, port_b):

        async def go():
            async with (
                SMCPClient(f"ws://127.0.0.1:{port_b}", "key-peer", server_key=_pin(b)) as to_b,
                SMCPClient(f"ws://127.0.0.1:{port_a}", "key-peer", server_key=_pin(a)) as to_a,
            ):

                async def invoke_b(tool, **params):
                    return await to_b.call_tool(tool, params)

                async def invoke_a(tool, **params):
                    return await to_a.call_tool(tool, params)

                assert "federated_result" in await to_a.tools()
                task = {"type": "agent", "to": "bob", "task": "rotate the logs"}
                ack = await fed.forward_request(
                    invoke_b, "nodeA", "nodeB", task, _token(issuer[0]), hmac_secret=SECRET,
                    inbox=a.federation_results, reply_modes=("pull", "push"),
                )
                ticket = ack["reply"]["ticket"]
                waiting = asyncio.ensure_future(a.wait_results(ticket, timeout=10))
                b.hub.call("bob", "agent_task_update",
                           {"task_id": ack["result"]["task_id"], "status": "running"})
                b.hub.call("bob", "agent_task_update",
                           {"task_id": ack["result"]["task_id"], "status": "done",
                            "result": "rotated"})
                signed = b.hub.result_poll(ticket, 0, "nodeA")["results"]
                seen["first"] = await fed.push_results(invoke_a, "nodeB", "nodeA", signed[:1])
                seen["woke"] = [m["status"] for m in await waiting]
                seen["all"] = await fed.push_results(invoke_a, "nodeB", "nodeA", signed)
                seen["again"] = await fed.push_results(invoke_a, "nodeB", "nodeA", signed)
                # a worker that is not the one the task went to, under its own session
                with pytest.raises(SMCPError, match="not from the node"):
                    await fed.push_results(invoke_a, "nodeC", "nodeA", signed)
                # a ticket that asked for pull only takes no push
                pull_only = await fed.forward_request(
                    invoke_b, "nodeA", "nodeB", {"type": "agent", "to": "bob", "task": "t"},
                    _token(issuer[0]), hmac_secret=SECRET, inbox=a.federation_results,
                )
                b.hub.call("bob", "agent_task_update",
                           {"task_id": pull_only["result"]["task_id"], "status": "running"})
                more = b.hub.result_poll(pull_only["reply"]["ticket"], 0, "nodeA")["results"]
                with pytest.raises(SMCPError, match="poll only"):
                    await fed.push_results(invoke_a, "nodeB", "nodeA", more)
                return ticket

        ticket = asyncio.run(go())
    record = a.federation_results.tickets[ticket]
    assert seen["first"] == 1 and seen["woke"] == ["running"]
    assert seen["all"] == seen["again"] == len(record["results"])
    assert [m["status"] for m in record["results"]] == ["running", "done"]
    assert record["final"] and record["results"][-1]["result"] == "rotated"
    events = [e for e in a.hub.audit.tail(200) if e["event"] == "federated_result"]
    assert events and events[-1]["final"] is True
