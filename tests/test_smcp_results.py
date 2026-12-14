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
