# Running a central memory server

One zettel server can hold the memory of all your agents: on a machine in your
network, or behind a firewall that accepts no inbound connections, reached
through a DMZ or jump host. Agents connect over [SMCP](https://github.com/KellerKev/smcp) 4.0 from Python, from the
shell, or as an MCP server in Claude Code or any other MCP client.

- [How it fits together](#how-it-fits-together)
- [Run it with Docker Compose](#run-it-with-docker-compose)
- [Add an agent](#add-an-agent)
- [Connect an agent](#connect-an-agent)
- [Behind a firewall: through a DMZ host](#behind-a-firewall-through-a-dmz-host)
- [Without containers: systemd](#without-containers-systemd)
- [What protects what](#what-protects-what)
- [Operating it](#operating-it)

## How it fits together

```
 agents (Claude Code, wolfgang,           DMZ / jump host            zettel host (no inbound)
 scripts, other machines)                 ───────────────            ────────────────────────
   SMCP 4.0 client ── wss ──▶  Caddy (TLS) ─▶ 127.0.0.1:8765 ◀── ssh -R ── zettel SMCP server
   or MCP bridge                 or a rixi gateway  ◀────── rixi-tunnel ──        :8765
```

Trust runs end to end, from each agent to the zettel server:

- the server has an Ed25519 key, and every agent **pins** its public key, so a
  proxy, tunnel or gateway in between sees only ciphertext and cannot pose as
  the server;
- every agent has an **API key**, bound to a namespace, and its own **client
  key**; the server accepts that API key only from a session that proved that
  client key, so a leaked API key alone opens nothing;
- each session has its own keys (forward secrecy). The protocol is specified
  in the SMCP spec, §10 ([`smcp` repo, `docs/SMCP_PROTOCOL.md`](https://github.com/KellerKev/smcp/blob/main/docs/SMCP_PROTOCOL.md)).

TLS in front (Caddy) is still worth having: it keeps the connection metadata
private and lets you use ordinary certificates and firewall rules.

## Run it with Docker Compose

`deploy/compose.yaml` runs the server on an internal network with Caddy in
front for TLS.

```bash
cd deploy
cp env.example .env       # then edit: domain, TLS mode, keys (see below)
docker compose up -d --build
docker compose ps         # zettel: healthy
docker compose exec zettel python -m zettelkasten_memory.adapters.smcp_client pubkey /data/server.key
```

The key printed last is the **server key** every agent pins. It is made on
first start and kept in the `zettel-data` volume with the store.

`.env` holds:

| setting | what to put there |
|---|---|
| `ZETTEL_DOMAIN` | the name agents connect to, e.g. `memory.internal.example` |
| `ZETTEL_TLS` | `internal`: Caddy's own CA, for a network without public DNS. Agents trust its root certificate, `docker compose cp caddy:/data/caddy/pki/authorities/local/root.crt .`<br>an email address: a Let's Encrypt certificate (the name must resolve to this host and port 80 be reachable)<br>`/certs/cert.pem /certs/key.pem`: your own certificate (mount `/certs` into the caddy service) |
| `ZETTEL_ALLOW_FROM` | source ranges allowed to connect, e.g. `10.0.0.0/8 192.168.0.0/16` |
| `ZETTEL_SMCP_V4_ONLY=1` | SMCP 4.0 only: no shared channel secret exists |
| `ZETTEL_SMCP_API_KEYS` | one `api-key=namespace` pair per agent |
| `ZETTEL_SMCP_CLIENT_KEYS` + `ZETTEL_SMCP_REQUIRE_CLIENT_KEY=1` | one `api-key=client-public-key` pair per agent |
| `ZETTEL_SMCP_PROTECTED_NAMESPACES` | namespaces several agents share, which only an admin key may delete from |
| `ZETTEL_MEMORY_KEY` | `openssl rand -hex 32`: the store is encrypted with it. **Back it up**; without it the store cannot be read |

To embed with a provider or rerank, add flags to `command:` in `compose.yaml`
(`--provider ollama --base-url http://ollama:11434`, `--rerank cross-encoder`
with `ZETTEL_EXTRAS=smcp,rerank-local`). The server's network has no route
out, so a provider must run on that network too, or the `zettel` service must
join the `edge` network as well.

Check it from any machine that can reach it:

```bash
curl --cacert root.crt https://memory.internal.example/healthz
# {"status": "ok", "node_id": "zettel-memory", "smcp": ["4.0"], "version": "..."}
```

`/healthz` says only that the server is up and which protocol versions it
speaks, nothing about the memories.

## Add an agent

1. **On the agent's machine**, make its key (it never leaves that machine):

   ```bash
   python -m zettelkasten_memory.adapters.smcp_client keygen ~/.config/zettel/agent.key
   # prints its public key, e.g. 168cfd85...e792
   ```

2. **On the server**, give it an API key bound to a namespace and register its
   public key. In `.env`:

   ```bash
   # openssl rand -hex 24  -> the agent's API key
   ZETTEL_SMCP_API_KEYS=...,3f9c...=team
   ZETTEL_SMCP_CLIENT_KEYS=...,3f9c...=168cfd85...e792
   ZETTEL_SMCP_AGENTS=...,3f9c...=laptop-claude      # its name, with the hub (below)
   ```

   then `docker compose up -d` (the server restarts; connected agents
   reconnect by themselves).

3. **Give the agent** the URL, its API key, the server key to pin, and with
   `ZETTEL_TLS=internal` the CA certificate.

**Namespaces.** Each API key is bound to one namespace. For "all my agents'
knowledge in one place", give every agent its own API key bound to the same
shared namespace (`team` above) and protect it. Each memory records which key
wrote it (`recorded_by`), and one agent can be cut off without touching the
others. An agent that also needs a private namespace gets a second API key and
a second connection.

## Connect an agent

Every client reads the same settings:

| variable | value |
|---|---|
| `ZETTEL_SMCP_URL` | `wss://memory.internal.example` (or `ws://127.0.0.1:...` through a local tunnel end) |
| `ZETTEL_SMCP_API_KEY` | the agent's API key (from the environment only, never a flag) |
| `ZETTEL_SMCP_SERVER_KEY` | the server key to pin |
| `ZETTEL_SMCP_CLIENT_KEY_FILE` | `~/.config/zettel/agent.key` |
| `ZETTEL_SMCP_CA_FILE` | the CA certificate, with `ZETTEL_TLS=internal` |
| `ZETTEL_SMCP_CLIENT_ID` | a name for logs, e.g. `laptop-claude` |

Without a pinned key the client refuses to connect, unless it is given
`ZETTEL_SMCP_KNOWN_KEYS=<file>`. Then it records the first key it sees and
refuses a different one later, like SSH's `known_hosts`.

**Shell:**

```bash
python -m zettelkasten_memory.adapters.smcp_client ping
python -m zettelkasten_memory.adapters.smcp_client call memory_store content="the deploy window is Friday"
python -m zettelkasten_memory.adapters.smcp_client call memory_search query="deploy window" limit=5
```

**Python:**

```python
from zettelkasten_memory.adapters.smcp_client import SMCPClient, connect_sync

async with SMCPClient(url, api_key, server_key=SERVER_KEY,
                      identity="~/.config/zettel/agent.key") as mem:
    await mem.call("memory_store", content="the deploy window is Friday")
    hits = await mem.call("memory_search", query="deploy window")

with connect_sync(url, api_key, server_key=SERVER_KEY, identity=...) as mem:   # synchronous code
    mem.call("memory_search", query="deploy window")
```

The client renews its session token before it expires, and re-opens a dropped
connection before the next request. A request that was already sent is never
repeated.

**Claude Code, or any MCP client:** the bridge is a local stdio MCP server
whose tools are the central server's tools.

```bash
claude mcp add zettel \
  --env ZETTEL_SMCP_URL=wss://memory.internal.example \
  --env ZETTEL_SMCP_SERVER_KEY=59ab65a9... \
  --env ZETTEL_SMCP_CLIENT_KEY_FILE=~/.config/zettel/agent.key \
  --env ZETTEL_SMCP_CA_FILE=~/.config/zettel/root.crt \
  --env ZETTEL_SMCP_API_KEY=3f9c... \
  -- python -m zettelkasten_memory.adapters.smcp_client mcp
```

The API key ends up in Claude Code's configuration file. With
`ZETTEL_SMCP_REQUIRE_CLIENT_KEY=1` it is useless without the agent's key file,
which stays readable by its owner only.

**Other SMCP 4.0 peers** connect the same way: current malgra and rixi agent
releases speak 4.0. Register the peer's identity key in
`ZETTEL_SMCP_CLIENT_KEYS` for its API key, and pin the server key on its side.
Clients that speak only SMCP 3 can still connect when the server is not
`V4_ONLY`. They need the shared `ZETTEL_SMCP_SECRET_KEY`, which every v3
participant holds.

## Agents working together: the hub

With `ZETTEL_SMCP_HUB=1` the server is also where its agents find each other,
leave each other messages and hand each other work. The hub's tools appear next
to the memory tools, over SMCP and through the MCP bridge, so Claude Code sees
them too:

| tool | what it does |
|---|---|
| `agent_register` | describe yourself: what you do, your skills |
| `agent_list` | who you can reach: online now or when last seen, skills, whether you may message or delegate to them |
| `agent_send` | a message into another agent's inbox (text or any JSON) |
| `agent_inbox` | your unacknowledged mail, oldest first; `wait=20` holds the call until something arrives |
| `agent_ack` | acknowledge mail you have handled |
| `agent_delegate` | hand a task to another agent, optionally granting it memory tools on your memory |
| `agent_task_update` | the assignee reports: `accepted`, `running`, `done` (with a result), `failed`, `rejected` |
| `agent_task_status`, `agent_tasks` | follow a task (and what was delegated from it), list yours |
| `agent_task_cancel` | cancel a task you delegated, and everything delegated from it |
| `agent_audit` | the audit log (admin keys only) |

**Names.** An agent's name is what the server says its key is, never what the
agent claims. Name each key in `ZETTEL_SMCP_AGENTS` (`api_key=name`); a key
without a name is known by its namespace, so agents sharing a namespace without
names would share one inbox.

```bash
ZETTEL_SMCP_HUB=1
ZETTEL_SMCP_AGENTS=3f9c...=laptop-claude,8a1e...=build-bot,c07d...=researcher
```

**A task that lends memory.** `grant` lets the assignee use memory tools on
the delegator's namespace for as long as the task is open (pending, accepted
or running). It can be any of the read tools and `memory_store`, never a
delete. The assignee passes `task_id` with the memory call:

```text
laptop-claude: agent_delegate to=researcher task="what do we know about the payments outage?"
               grant=["memory_search", "memory_store"]
researcher:    agent_inbox wait=20                         -> the task, with its task_id
researcher:    memory_search query="payments outage" task_id=task_...    (laptop-claude's memory)
researcher:    memory_store content="root cause: ..." task_id=task_...   (recorded as "researcher for task_...")
researcher:    agent_task_update task_id=task_... status=done result={...}
laptop-claude: agent_inbox                                 -> the update with the result
```

Once the task is done, failed, cancelled or expired, the grant is gone.

**Delegating further.** An assignee may pass part of its task on
(`parent_task=<its task id>`). Each hop can only narrow, as in SMCP's
delegation chains: the sub-task grants at most its parent's tools on the same
memory, ends no later, has one hop less of the budget (`max_depth` on the first
task, default 3, at most 8), and no agent appears twice. Everybody up the chain
can follow the sub-tasks, and ending or cancelling a task cancels what was
delegated from it.

**Who may contact whom.** On a server with one namespace every agent may
message and delegate to every other. On a server with several namespaces the
default is `same-namespace`: an agent sees and reaches only agents that share a
namespace with it (its keys' namespaces; for a federated user, the namespace
`ZETTEL_SMCP_FEDERATION_USERS` maps it to; for a front end's agent, the
namespaces the front end called for it from). Agents in other namespaces do not
even appear in `agent_list`. `ZETTEL_SMCP_HUB_POLICY` changes that: `open`
(everyone, with a warning in the log), `same-namespace`, or JSON (inline or a
file path):

```json
{"groups": {"team": ["laptop-claude", "researcher"]},
 "same_namespace": true,
 "rules": [{"from": "@team", "to": "@team", "allow": ["message", "delegate"]},
           {"from": "*", "to": "build-bot", "allow": ["message"]}]}
```

A pattern is a name, a glob (`build-*`) or `@group`. A JSON policy allows only
what its rules say, plus sharing a namespace when `same_namespace` is true. An
agent may always answer whoever wrote to it, and `agent_list` shows only the
agents a caller may reach. The server refuses to start with a policy it cannot
read.

Upgrading from 0.13: a server with several namespaces and no policy used to let
every agent reach every other. Set `ZETTEL_SMCP_HUB_POLICY=open` to keep that.

**What is kept, and where.** Messages stay until acknowledged or expired
(`ttl_seconds`, default 7 days, at most `ZETTEL_SMCP_HUB_MAX_TTL`). A full inbox
(`ZETTEL_SMCP_HUB_INBOX_LIMIT`, default 1,000) refuses new mail rather than
dropping old. Messages and results are at most `ZETTEL_SMCP_HUB_MAX_BYTES`
(64 KiB). The hub's state goes to `memory.bin.hub` (a snapshot) and
`memory.bin.hub.journal` next to the store. Each change appends one record to
the journal rather than rewriting everything, and the journal is folded into a
new snapshot every 2,000 records. Both are encrypted with the memory key. Each
journal record is sealed with a key kept inside the encrypted snapshot and bound
to its position, so a record that was altered, moved or removed is refused when
the hub starts. Every hub event, refusals included, is appended
to `memory.bin.hub.audit.jsonl`: who, what, to whom, sizes and statuses, never
a message body. Each line carries the hash of the one before, so a removed or
changed line shows:

```bash
docker compose exec zettel python -m zettelkasten_memory.adapters.smcp_hub \
  verify-audit /data/memory.bin.hub.audit.jsonl          # "intact: 1,204 entries"
```

**A copy of the audit log off the host.** The chain cannot show that someone
with write access rewrote the file from some line on, or cut it short. A copy
kept elsewhere can. `ZETTEL_SMCP_HUB_AUDIT_SINK` sends every entry, as it is
written, to one of:

| Sink | Example |
|---|---|
| a file on another disk or mount (an append-only file, a WORM share) | `file:/mnt/audit/zettel-hub.jsonl` |
| a syslog collector, UDP or TCP | `syslog://logs.internal:514`, `syslog+tcp://logs.internal:6514` |
| an HTTPS collector (batches of JSON lines; `Authorization: Bearer $ZETTEL_SMCP_HUB_AUDIT_SINK_TOKEN` when set) | `https://audit.internal/ingest` |

Entries go out from a background thread, so a slow sink never holds up a call.
While a sink is down, entries are retried and kept, up to 100,000. Then check
the log against the copy (syslog prefixes are skipped):

```bash
python -m zettelkasten_memory.adapters.smcp_hub verify-audit memory.bin.hub.audit.jsonl \
  --against /mnt/audit/zettel-hub.jsonl     # "intact: 1,204 entries; 1,204 entries match the copy"
```

An entry in the copy that is missing from the log, or differs from it, is
reported as cut short or rewritten.

**Waiting for mail.** `agent_inbox wait=N` (at most 25 seconds) answers as
soon as mail arrives. Over SMCP 4.0 a waiting call does not hold up the
connection: the client can search, store and send on the same session while
its inbox waits, because each answer names the request it answers. Each
connection can have up to 16 calls waiting at once. A version 3 client still
gets its answers in order, so there a waiting inbox waits in line.

**From another node.** A federated peer
([guide](guide.md#a2a-federation-receiver)) can forward a task to one of the
hub's agents (`{"type": "agent", "to": "researcher", "task": "..."}`) and ask
how it is going (`{"type": "agent_status", "task_id": ...}`). The sender
appears as `node:<node id>/<user>`, which policy rules can name. A sender that
forwards the task with a reply ticket (SMCP A2A §9) gets every change back as a
result signed by this node (set `ZETTEL_SMCP_FEDERATION_KEY` to its RSA proof
key), fetched with `federated_result_poll` over its own connection. The other
way round, for a task this node forwarded with a push ticket, the worker can push
the results here with `federated_result` (see the
[guide](guide.md#a2a-federation-receiver)). A sender
without §9 can wait instead: `"wait": 20` on an `agent` task holds the answer
until the task is finished (or 25 seconds at most), and on `agent_status` until
the task changes after `"after"` (the `updated_at` the sender last saw).

**Several server processes.** Processes started with the same `--persist`
file share one store, one hub and one set of used federation proofs. Each call
holds the files' lock and first reads what the others wrote. Presence is the
union of their connections; a process that dies without shutting down drops
out after two minutes. An inbox waiting on one process wakes, within half a
second, for mail delivered through another. Run them behind a load balancer on
different ports, or on one port with `ZETTEL_SMCP_REUSE_PORT=1` (Linux, BSD).
They share `server.key`, and the key that signs session tokens is derived from
it, so a token from one process is valid on the others with nothing to set.
The processes must share a local filesystem: they coordinate with
file locks, which network filesystems do not reliably provide.

## Behind a firewall: through a DMZ host

The zettel host dials out; nothing reaches it from outside. Agents connect to
the DMZ host.

### SSH jump host

The simplest route: a reverse SSH tunnel from the zettel host to the DMZ host,
and Caddy on the DMZ host for TLS.

On the **DMZ host**:

1. A user for the tunnel, which may do nothing but hold one listening port:
   `useradd -m -s /usr/sbin/nologin zettel-tunnel`, its key in
   `~zettel-tunnel/.ssh/authorized_keys` as in
   [`deploy/dmz/authorized_keys.example`](../deploy/dmz/authorized_keys.example),
   and [`deploy/dmz/sshd-zettel-tunnel.conf`](../deploy/dmz/sshd-zettel-tunnel.conf)
   in `/etc/ssh/sshd_config.d/` (then `sshd -t && systemctl reload ssh`). The
   sshd block matters: the key option that allows a listening port would
   otherwise also let the key forward *into* the DMZ.
2. Caddy as in [`deploy/dmz/Caddyfile`](../deploy/dmz/Caddyfile), forwarding
   your domain to `127.0.0.1:8765`.

On the **zettel host**:

1. The server, bound to loopback (`deploy/systemd/zettel-smcp.service`, or
   compose with the caddy service removed and `127.0.0.1:8765:8765` published).
2. The tunnel, kept up by
   [`deploy/systemd/zettel-ssh-tunnel.service`](../deploy/systemd/zettel-ssh-tunnel.service)
   (autossh, `-R 127.0.0.1:8765:127.0.0.1:8765`, the DMZ host's key pinned in
   `/etc/zettel/known_hosts`).

Tested: with that configuration the DMZ host reaches the server through the
tunnel. The tunnel key cannot open another listening port, run a command, or
forward into the DMZ.

### rixi gateway

If you run a [rixi](https://github.com/KellerKev/rixi) gateway, it can be the
DMZ relay. Its tunnel forwards raw TCP, and SMCP passes through it unchanged.
Use rixi 0.17.8 or later with node tokens, so that only the zettel host can
register as `zettel-memory`.

```bash
# DMZ host: the gateway, refusing nodes that cannot prove their token
export RIXI_GATEWAY_SECRET=... RIXI_GATEWAY_NODE_SECRET=...
python -m gateway --ws-bind 0.0.0.0:7100 --require-node-tokens
python -m gateway --print-node-token zettel-memory      # -> the zettel host's token

# zettel host (deploy/systemd/zettel-rixi-tunnel.service)
RIXI_TUNNEL_SECRET=... RIXI_NODE_TOKEN=<token> rixi-tunnel connect \
    --to ws://dmz.example.org:7100 --target 127.0.0.1:8765 --node-id zettel-memory

# each agent's machine: a local end of the route, then the client as usual
RIXI_GATEWAY_SECRET=... python -m gateway.client --to ws://dmz.example.org:7100 \
    --node-id laptop --route zettel-memory --bind 127.0.0.1:8765
ZETTEL_SMCP_URL=ws://127.0.0.1:8765 python -m zettelkasten_memory.adapters.smcp_client ping
```

The gateway speaks plain WebSocket with its own AES-GCM framing; put a TLS
proxy in front of port 7100 for `wss://`.

Tested end to end with rixi 0.17.8: a tunnel without the node token is refused
("node did not prove its registration token"), the one with it registers, and
an agent routed through the gateway stores and searches memories.

Older gateways (before node tokens) let a second registration under the same
name take over the route. Tested against one: an impostor registered as
`zettel-memory` and the route led to it. The pinned client refused it before
sending its API key ("the server's key is not the pinned one"), so nothing
leaked, but agents were cut off until the impostor left. Pinning protects the
data either way; node tokens protect the route.

## Without containers: systemd

[`deploy/systemd/zettel-smcp.service`](../deploy/systemd/zettel-smcp.service)
runs the server under its own throw-away user (`DynamicUser`). Only its state
directory (`/var/lib/zettel`, 0700) is writable, and the rest of the system is
read-only to it. `systemd-analyze security` rates it 3.2 ("OK").

```bash
python3 -m venv /opt/zettel
/opt/zettel/bin/pip install 'zettelkasten-memory[smcp] @ git+https://github.com/KellerKev/zettelkasten-memory'
install -d -m 0700 /etc/zettel
install -m 0600 deploy/env.example /etc/zettel/smcp.env    # edit; ZETTEL_SMCP_IDENTITY_KEY=/var/lib/zettel/server.key
cp deploy/systemd/zettel-smcp.service /etc/systemd/system/
systemctl enable --now zettel-smcp
journalctl -u zettel-smcp | grep "server key"
```

It binds to `127.0.0.1:8765`. Put Caddy in front, or one of the tunnels above.

## What protects what

| layer | protects against | does not protect against |
|---|---|---|
| pinned server key (SMCP 4.0) | a proxy, tunnel or gateway posing as the server; a relay reading or changing messages | a stolen server key file (keep `/data/server.key` as secret as the store) |
| client key bound to the API key | a leaked API key used from elsewhere | a compromised agent machine (its key file and API key together) |
| API key → namespace | an agent reading or writing another namespace | agents that share a namespace seeing each other's memories (by design) |
| protected namespace | an agent deleting what the team shares | an agent storing nonsense there (`recorded_by` says who) |
| hub names from keys | an agent posing as another to send, read mail or take over a task | a compromised agent acting as itself |
| hub policy | agents contacting agents they should not | spam between agents the policy allows (inbox and size limits cap it) |
| task grants | an assignee keeping access after the task, widening it down a chain, or deleting | what an assignee does with what it read while the task was open |
| hub audit chain | a line of the audit log quietly removed or changed | someone rewriting the whole file from that line on, unless a copy goes off the host |
| hub audit sink | the log rewritten or cut short on the host (`verify-audit --against`) | someone who can also write where the copy goes |
| encryption at rest | a copied volume or backup | someone with the memory key and the volume |
| TLS (Caddy) | connection metadata on the wire; scanners on the open port | nothing more: trust comes from the pinned key |
| `ZETTEL_ALLOW_FROM` / firewall | unknown networks reaching the port | anyone inside an allowed range |

## Operating it

- **Health:** `GET /healthz` on the server port, which the container health
  check and Caddy both use.
- **Logs:** `docker compose logs -f zettel`, or `journalctl -u zettel-smcp`.
  Connections are logged with the peer address, and refused handshakes,
  refused messages and failed authentications are logged too.
- **Backups:** the `zettel-data` volume (`memory.bin` and, with the hub,
  `memory.bin.hub` and `memory.bin.hub.journal`, all encrypted, the hub's audit
  log, and `server.key`, which also signs session tokens; a server without one
  keeps that key in `memory.bin.tokens`)
  plus `ZETTEL_MEMORY_KEY`, stored apart from each other.
  Restoring the server key keeps every agent's pin valid; losing it means a
  new key and re-pinning every agent.
- **Revoking an agent:** remove its API key from `ZETTEL_SMCP_API_KEYS` and
  `ZETTEL_SMCP_CLIENT_KEYS`, then restart.
- **Rotating an agent's key:** list both client keys for its API key
  (`key=old,key=new`), switch the agent to the new key file, then remove the
  old entry.
- **Restarts:** SIGTERM saves what reads changed, then exits. Agents reconnect
  on their next request.
- **Limits:** several server processes may share one store, on one host
  (or one local filesystem). There is no high-availability pair across hosts. The store is designed for tens of thousands of
  memories per namespace (see [Store size](guide.md#store-size-max_zettels-default-20000)).
