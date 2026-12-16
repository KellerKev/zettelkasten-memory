# Proposal: results that find their way back (SMCP A2A §9)

Status: **adopted** as §9 of the [SMCP](https://github.com/KellerKev/smcp) A2A spec (`smcp/docs/SMCP_A2A_SPEC.md`,
smcp 5bff5d9), which is normative; this is the design note behind it. Implemented
in the smcp reference, rixi, and zettel (worker side 0.16.0, results pushed to it
0.18.0); malgra has the worker side and a polling sender.

## 1. Problem

A forwarded task (§4) gets one answer: the acknowledgement of `federated_forward`.
A task that takes minutes or hours (a hub agent working on it, a long job) has no
way to report back. The receiver cannot simply forward the result to the node that
sent the task: that is a new forwarded request whose chain would visit the sender
again, which §6 refuses as a loop, and it would need authority the receiver does
not have. Today a sender can only ask again, or (zettel 0.14) hold a status request
open with `wait`.

## 2. Goals and non-goals

- The node that forwarded a task (the *sender*) learns of every change in the task
  (progress, result, failure), soon after it happens.
- A result is authenticated as coming from the node the task was forwarded to (the
  *worker*) and bound to that one task. It cannot be replayed, reordered or moved
  onto another task.
- A result carries **no authority**: it is data. Delivering one never runs
  anything at the sender and needs no client token. That is why it is not a chain
  loop.
- It works when only the sender can open connections (the worker is behind a
  firewall or DMZ, or the sender is). That is the common deployment.
- An older node that does not know any of this still works as before.
- Not a goal: end-to-end results across several hops. Each hop answers only its
  own sender (§8).

## 3. Overview

1. When forwarding, the sender adds a **reply ticket** to the request: a random id
   it remembers, the time it accepts results until, and how it wants them. The
   forwarding proof commits to the ticket.
2. The worker keeps the ticket with the task. Whenever the task changes, it makes
   a **result message**, numbered from 1 and signed with its §5 key.
3. The sender gets the messages in one of two ways:
   - **pull**: over a connection it opened, `federated_result_poll` returns the
     messages after the last one it has, waiting up to `wait` seconds for a new
     one. This always works, because it is the direction the task already took.
   - **push**: when the worker can reach the sender, it calls the sender's
     `federated_result` itself.
4. The sender checks every message (§6) and acknowledges what it has. The worker
   may then forget it.

## 4. The reply ticket

The request payload (the object encrypted in `federated_forward`, next to `task`
and `delegation_chain`) carries:

```json
"reply": {
  "typ": "smcp-reply", "v": 1,
  "ticket": "<64 hex: 32 random bytes>",
  "to": "nodeA",
  "accept_until": 1700086400.0,
  "modes": ["pull", "push"]
}
```

- `to` is the sender's node id. It must equal `proof.forwarded_by`.
- `accept_until` is chosen by the sender. It is the latest a result is useful, at
  most 30 days ahead. It does not have to stay within the client token's `exp`,
  because a result carries no authority.
- `modes` lists the delivery ways the sender accepts. `pull` must always be
  included.

The forwarding proof carries `reply_tip` = SHA-256 (hex) of the canonical JSON of
`reply`. Like `chain_tip`, it is present only when a `reply` is sent, so
proofs without one keep their canonical form, and an older receiver still verifies
the signature, since every field of the proof is signed.

A receiver that does not support §9 ignores `reply`. The sender knows from
capability discovery (`federated_result_poll` is listed) whether to expect results.

## 5. The result message

```json
{
  "typ": "smcp-result", "v": 1,
  "ticket": "<the ticket>",
  "task_hash": "<the task_hash of the forwarding proof>",
  "from": "nodeB", "to": "nodeA",
  "seq": 3,
  "status": "running" | "done" | "failed" | "rejected" | "cancelled" | "expired",
  "final": false,
  "result": <any JSON or null>,
  "note": "<string or null>",
  "issued_at": 1700000123.0
}
```

carried as `{"result": {...}, "signature": "<hex>", "sig_alg": "PS256"|"HS256"}`.
It is signed by `from`, under the canonical JSON, with the same key, scheme and
algorithm pinning as its forwarding proofs (§5). Messages for one ticket are
numbered 1, 2, 3, … without gaps. A message with `final: true` is the last one.

## 6. Verification (normative), at the sender

For each result message:

- the ticket is one this node issued and still remembers, `issued_at` is no later
  than `accept_until`, and not more than 60 s in the future;
- `to` is this node; `from` is the node the ticket's task was forwarded to, and,
  for push, the authenticated sender of the call (`from_node`);
- `task_hash` is the one the ticket's task was forwarded with;
- the signature is valid for `from` under §5's pinning (a node with a registered
  public key must use PS256);
- `seq` is exactly one more than the last accepted for this ticket. A lower one is
  a duplicate and is dropped; a gap means asking again (pull) from the last
  accepted one;
- nothing after a `final` message is accepted, and the ticket is forgotten once
  the final message is acknowledged or `accept_until` passes.

A result message is never executed, and is never treated as a request or as a
delegation. It is handed to whatever started the task: an agent's inbox, a
waiting call, a callback.

## 7. Capabilities

**`federated_result_poll`** (at the worker; the sender calls it):

```json
{"from_node": "nodeA", "encrypted_request": {...}}
// decrypted: {"ticket": "...", "after": 2, "wait": 20}
// answer (encrypted under the same session): {"results": [<signed result>, ...], "more": false}
```

It runs under the same §7 session keys as `federated_forward` (a fresh
`federated_key_exchange` when there is none). Only the node named in the ticket's
`to` may poll it. `wait` is at most 25 s. The worker answers as soon as there is a
message after `after`, or when the time is up (empty `results`). Polling with
`after: n` acknowledges messages 1…n: the worker may forget them.

**`federated_result`** (at the sender; the worker calls it, push mode):

```json
{"from_node": "nodeB", "encrypted_request": {...}}
// decrypted: {"results": [<signed result>, ...]}
// answer: {"accepted": 3}    (the highest seq accepted, which acknowledges up to it)
```

The worker needs a session with the sender for this: an API key there, or a 4.0
client key the sender registered. Without one, results are pull only.

Both are advertised in capability discovery, like `federated_forward`.

## 8. Several hops

When A forwards to B and B delegates part of the task to C, B issues its own
ticket to C. C's results come to B. B decides what of them goes into its own
results for A's ticket, and signs those itself. A never sees a message from C, and
needs no key of C. This mirrors §6: each hop answers to the one before it.

## 9. Limits and housekeeping

- A worker keeps at most N unacknowledged messages per ticket (suggested 100;
  older non-final ones may be merged into the latest), and a size cap per message
  (suggested 64 KiB).
- A worker forgets a ticket at `accept_until`, or once the final message is
  acknowledged.
- A sender caps the open tickets per peer.

## 10. Security considerations

- Results carry no client token and no authority: a stolen result message lets
  its holder do nothing but read it, and it travels encrypted under §7.
- A ticket is unguessable (256 bits) and still useless to a third party: results
  must also be signed by the worker and, for poll, the poller must be the
  ticket's `to`.
- `reply_tip` in the proof stops a relay from swapping the ticket or the address.
- The worker is trusted to report truthfully. It was trusted with the task.
- `seq` with gap detection stops replay and reordering. `final` stops a late
  message from reopening a finished task.

## 11. Related fix: the HS256 proof key (§5)

§5 keys HS256 proofs with `jwt_secret`, the key that also signs a node's
transport session tokens. Every peer that can check such a proof holds that key,
and could mint session tokens for any namespace of that node. Proposed: a
separate `federation_hmac_secret` (as zettel and rixi already accept), and
"HS256 proofs MUST NOT be keyed with the transport token key". zettel 0.14.1
derives its token key from its identity key when none is set, so there it is
already independent unless both are set to the same value.

## 12. Conformance vectors to add

Under a new `result` section of `federation_conformance_vectors.json`:
- the canonical JSON and SHA-256 of a `reply` object (`reply_tip`);
- a proof with `reply_tip`, its canonical form and HS256 signature;
- the canonical JSON of a result message and its HS256 signature;
- negative cases: wrong `to`, wrong `from`, wrong `task_hash`, a seq gap, a seq
  repeat, after `final`, past `accept_until`, HS256 from a node with a registered
  key.

## 13. Rollout

1. The smcp reference (`smcp_federated_auth.py`) and the vectors.
2. zettel as worker: hub tasks forwarded from other nodes produce result
   messages. `agent_status` with `wait` stays for senders without §9.
3. rixi as sender and worker. malgra as sender, once it has a sender (see the
   malgra brief).
