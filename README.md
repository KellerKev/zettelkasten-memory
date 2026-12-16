# zettelkasten-memory

**Private, linked long-term memory for AI agents.**

## Why zettelkasten-memory

AI agents lose what they learned at the end of each session, so users repeat themselves and agents
repeat their mistakes. The usual remedy, a vector store of past conversations, introduces a new
risk: personal data stored in plain text, copied to third-party embedding services, and held in an
index shared by every user and tenant.

zettelkasten-memory gives agents durable memory without that exposure. Memories are linked into a
knowledge graph so that related knowledge surfaces together, and they are protected before they
are stored, indexed or embedded.

## How it works

```mermaid
flowchart LR
    A[Agent] -->|add| C[Personal data<br/>replaced by tokens]
    C --> E[Tagged, scored<br/>and embedded]
    E --> K[Linked to related<br/>memories]
    K --> S[(Encrypted store<br/>one namespace per tenant)]
    A -->|search| R[Ranked by relevance: keywords + meaning,<br/>optional reranker, then importance and recency]
    S --> R
```

1. **Protect.** Personal data is replaced with deterministic tokens before a memory is indexed or
   sent to an embedding provider, and memories are encrypted at rest.
2. **Link.** Each memory (a "zettel") is tagged, carries the importance its writer gives it
   (0.5 by default; nothing is inferred) and is linked to the memories that are unusually
   similar to it (at most 10).
3. **Recall.** Search finds candidates by keywords and meaning together (hybrid), can rerank them
   with a cross-encoder, and lets importance and recency break near-ties. On the LoCoMo
   benchmark, 75% of the turns that answer a question are in the top 10 (hybrid + reranker);
   every default is measured, see [How search ranks](docs/guide.md#how-search-ranks). With a
   local LLM reading the results, an agent using zettel answers 77% of LoCoMo questions and 81%
   of LongMemEval's, 3.6 and 2 points behind an agent grepping the raw transcripts, with a
   seventh and a fifth of the context; see [How well it answers](docs/guide.md#how-well-it-answers).
4. **Isolate.** Each tenant's memories live in their own namespace at the storage level, which
   makes the library suitable for multi-tenant agent fleets.

## Capabilities

| Area | What it provides |
|---|---|
| **Security** | AES-256-GCM encryption at rest, deterministic personal-data tokenization (AES-SIV), storage-level namespace isolation, provenance on every memory (source, original text, trust level, authenticated writer) in context and as a filter |
| **Backends** | TF-IDF (no API keys), embeddings, hybrid (the default with a provider), and FAISS for scale, all updated incrementally (one embedding per stored memory); optional reranking (local cross-encoder, Cohere, Jina, Voyage, llama.cpp); optional vector compression (about 7.7x smaller than float32, measured) |
| **Embedding providers** | Ollama and sentence-transformers locally; OpenAI, Snowflake Cortex, Cohere and Voyage AI as services |
| **Coding agents** | memory for Claude Code and Mistral Vibe: one encrypted store with a namespace per repository, memories anchored to code that say when that code changed, a tree-sitter code index (symbols, references, a repository map), and hooks for a briefing at session start and checkpoints at compaction and session end; `zettel install` sets it up, see [agents](docs/agents.md) |
| **Integrations** | an MCP server for Claude Code, a multi-tenant [SMCP](https://github.com/KellerKev/smcp) server that runs federated requests inside their delegation chains, CrewAI and LangGraph adapters |
| **Agents working together** | an agent hub in the SMCP server: who is online, durable mailboxes, delegated tasks with results, memory lent to a task (narrowing down a delegation chain, never a delete), namespaces kept apart unless a policy says otherwise, and a hash-chained audit log that can be copied off the host; several server processes can share one hub; see [deployment](docs/deployment.md#agents-working-together-the-hub) |
| **Central deployment** | one server for all your agents, also behind a firewall through a DMZ or jump host: Docker Compose with Caddy TLS, systemd, SSH and rixi tunnel recipes; SMCP 4.0 end to end (pinned server key, per-agent keys, no shared secret) with a Python, shell and MCP-bridge client; see [deployment](docs/deployment.md) |
| **Memory management** | facts that change over time (superseding with history, `as_of` search, validity windows), importance decay and reinforcement, eviction, streaming persistence, consolidation and graph visualisation; erasure of what a person wrote or what mentions them (links and vectors included); several agents and processes sharing one store without losing writes |

## Quick start

```bash
pip install -e .            # or: pixi install
```

```python
from zettelkasten_memory import ZettelMemory

mem = ZettelMemory()
mem.add("The project uses FastAPI for the REST API layer")
mem.add("JWT authentication is used on all API endpoints")

for r in mem.search("what framework does the project use?"):
    print(f"{r.score:.3f}  {r.zettel.content}")
```

Encryption, tokenization and the SMCP server are installed with the `secure` extra:
`pip install zettelkasten-memory[secure]`. To run one memory server for all your agents, see
[Running a central memory server](docs/deployment.md): `cd deploy && docker compose up -d`.

## Which way to use it

| You want | Use |
|---|---|
| Claude Code or Mistral Vibe to remember across sessions and understand your code | `zettel install`, see [Coding with Claude Code and Vibe](#coding-with-claude-code-and-vibe) |
| The same memory for non-coding work in those agents | the same install, see [Other tasks](#other-tasks) |
| Memory in Claude Desktop or any other MCP client | the `zettel mcp` server, or the general MCP server ([guide](docs/guide.md#claude-code--mcp-server)) |
| Memory inside your own agent | the Python library, or the CrewAI and LangGraph adapters ([guide](docs/guide.md)) |
| One memory server for many agents, users or machines | the SMCP server with its agent hub ([deployment](docs/deployment.md)) |

## Coding with Claude Code and Vibe

Set it up once:

```bash
git clone https://github.com/KellerKev/zettelkasten-memory && cd zettelkasten-memory
pixi install -e agent
.pixi/envs/agent/bin/zettel install --dry-run   # shows every change first
.pixi/envs/agent/bin/zettel install             # or: install claude | install vibe
```

This sets up both agents:

- **MCP server:** registers `zettel` with Claude Code (all projects) and with Vibe.
- **Hooks:** a briefing when a session starts. In Claude Code, also a checkpoint before and
  after it compacts the conversation and when the session ends. In Vibe, also a checkpoint when
  the session ends.
- **Skills:** two skills that tell the agent when to use the tools.
- **`~/.zettel`:** created with an encryption key. If Ollama is running with
  `nomic-embed-text`, recall uses it for meaning as well as keywords.

Every file it changes is backed up first, and `zettel uninstall` removes exactly what it added.
Start a new session afterwards.

**What happens in a session**

- **Briefing:** the session opens with the last checkpoint, open todos, recent decisions,
  your preferences and a map of the code ranked by how much it is used. A decision about code
  that has changed since is flagged.
- **Recall and remember:** the agent recalls what earlier sessions decided before it starts, and
  stores decisions, facts, preferences and todos as it goes. A memory can name the code it is
  about (`code=["src/auth.py:refresh_token"]`). When that code changes, recall marks the memory
  CHANGED, MOVED or GONE, so the agent checks before relying on it.
- **Code tools:** instead of reading whole files, the agent can ask the code index: `repo_map`,
  `code_symbol`, `code_refs`, `code_outline`, `code_search`. The index covers Python,
  JavaScript, TypeScript, Rust, Go, Java, C, C++, Bash and Markdown, and stays current with
  uncommitted edits.
- **Checkpoints:** before compaction and at the end of a session a checkpoint records the
  commits, the edited files, the uncommitted changes and the last requests. In Claude Code it
  also keeps the compaction summary. The next session starts from it.

**What you do**

Mostly nothing: work as usual. To steer it, say so in plain words:

- "remember that we chose SQLite for the index because…"
- "remember globally that I want short commit messages"
- "what did we decide about the token refresh?"
- "add a todo to retry failed uploads"
- "checkpoint where we are"
- "remember for project x: the venue holds 200 people", and later, from any folder and in
  either agent, "what do we have on project x?"

Each memory belongs to the repository you are in. Repositories are named from their `origin`
remote, so every clone of a project shares its memories. Preferences go to `global`, which
every project sees. Names you give memories (tags such as "project x") cut across all of
that: asking by name finds them wherever they were stored.

You can also use it from the shell:

```bash
zettel brief                     # what the next session will see
zettel recall "token refresh"    # --scope repo|global|all, --kind decision|todo|...
zettel remember "Deploys go through staging" --kind decision --code deploy/run.sh
zettel recall --tag "project x"  # everything named project x, from every project
zettel tags                      # the names in use
zettel stale                     # memories whose code has changed since
zettel index --tree ~/src        # index every repository under a folder
zettel status                    # what is stored and indexed
```

**Bringing in what you have:**

- `zettel import-claude-memory` folds Claude Code's own memory files in, and each session start
  keeps them in sync.
- `zettel import-stash` imports a [stash](https://github.com/alash3al/stash) server.

The details are in [docs/agents.md](docs/agents.md).

## Other tasks

The same setup works outside code. A folder that isn't a git repository is a project too
(`local/<folder>`). Start Claude Code or Vibe in a folder for research, writing, finances or
operations, and its memories, todos and checkpoints stay with that folder, while your global
preferences follow you everywhere. Recall works the same way: ask "what do we know about…",
"remember that…", "what's still open here?".

For memory without the coding layer, there are three other ways in:

- **Claude Desktop or another MCP client:** add `zettel` as a stdio server. In Claude Desktop
  that is `~/Library/Application Support/Claude/claude_desktop_config.json`:

  ```json
  {"mcpServers": {"zettel": {"command": "/path/to/zettelkasten-memory/.pixi/envs/agent/bin/zettel",
                             "args": ["mcp"], "env": {"ZETTEL_AGENT": "claude-desktop"}}}}
  ```

  The folder the client starts it in (often your home folder) is its project, next to your
  global memories; set `"cwd"` to give it another. The general memory server
  (`python -m zettelkasten_memory.adapters.mcp_server`) is the other option: twelve
  `memory_*` tools, one namespace per server, and any embedding provider
  ([guide](docs/guide.md#claude-code--mcp-server)).
- **Your own agents:** use `ZettelMemory` directly (above), or the CrewAI and LangGraph
  adapters.
- **Many agents or machines:** run the SMCP server centrally. It gives each agent its own key
  and namespace, a hub where agents message and hand work to each other, and an audit log
  ([deployment](docs/deployment.md)).

## Documentation

The [complete guide](docs/guide.md) covers installation options, backends, embedding providers,
vector compression, the security features, the MCP and SMCP servers, the framework adapters,
configuration and development. [agents.md](docs/agents.md) covers zettel as the memory and
code index of Claude Code and Mistral Vibe, [deployment.md](docs/deployment.md) running a central
server behind a firewall, and [benchmarks/](benchmarks/) the measurements.

## Projects that work together

Five open projects, one job each: proof, a safe channel, the agent, memory, training. Each works on its own.

```mermaid
flowchart LR
    W["Wolfgang<br/>agent"] -- implements --> O["OAA<br/>proof formats"]
    W -- "tools over" --> S["SMCP<br/>secure channel"]
    W -- "remembers with" --> Z["Zettelkasten memory<br/>agent memory"]
    Z -- "served over" --> S
    R["Rixi<br/>AI and ML training"] -- "agents over" --> S
    O -- "spec 08 profiles" --> S
```

| Project | What it does | How it fits |
|---|---|---|
| [OAA](https://github.com/KellerKev/OAA) | Open specifications, test vectors and an offline verifier: evidence of what agents and gateways did | The formats the others implement; its spec 08 profiles SMCP |
| [SMCP](https://github.com/KellerKev/smcp) | Authenticated, encrypted tool calls between agents, tools and other agents | The channel Wolfgang, Zettelkasten memory and Rixi speak |
| [Wolfgang](https://github.com/KellerKev/wolfgang) | A security- and privacy-first agent harness | OAA's reference agent; remembers with Zettelkasten memory |
| **Zettelkasten memory** (this repository) | Private, linked long-term memory for agents | Wolfgang's graph memory; one memory server for many agents over SMCP |
| [Rixi](https://github.com/KellerKev/rixi) | An open platform for AI and ML training | Its agents work together over SMCP 4.0 |

## Contact and license

[MIT](LICENSE) © [Kevin Keller](https://kevinkeller.org). Contact: [kevinkeller.org/contact](https://kevinkeller.org/contact/).
