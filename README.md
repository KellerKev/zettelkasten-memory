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
| **Integrations** | an MCP server for Claude Code, a multi-tenant SMCP server that runs federated requests inside their delegation chains, CrewAI and LangGraph adapters |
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

## Documentation

The [complete guide](docs/guide.md) covers installation options, backends, embedding providers,
vector compression, the security features, the MCP and SMCP servers, the framework adapters,
configuration and development. [agents.md](docs/agents.md) covers zettel as the memory and
code index of Claude Code and Mistral Vibe, [deployment.md](docs/deployment.md) running a central
server behind a firewall, and [benchmarks/](benchmarks/) the measurements.

## Contact and license

[MIT](LICENSE) © [Kevin Keller](https://kevinkeller.org). Contact: [kevinkeller.org/contact](https://kevinkeller.org/contact/).
