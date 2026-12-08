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
    A -->|search| R[Ranked by similarity, importance,<br/>recency and connections]
    S --> R
```

1. **Protect.** Personal data is replaced with deterministic tokens before a memory is indexed or
   sent to an embedding provider, and memories are encrypted at rest.
2. **Link.** Each memory (a "zettel") is tagged, scored for importance and linked to related
   memories by semantic similarity.
3. **Recall.** Search ranks results by text similarity, importance, recency and graph connectivity,
   so well-connected, important memories surface first.
4. **Isolate.** Each tenant's memories live in their own namespace at the storage level, which
   makes the library suitable for multi-tenant agent fleets.

## Capabilities

| Area | What it provides |
|---|---|
| **Security** | AES-256-GCM encryption at rest, deterministic personal-data tokenization (AES-SIV), storage-level namespace isolation, provenance on every memory (source, original text, trust level, authenticated writer) in context and as a filter |
| **Backends** | TF-IDF (no API keys), embeddings, hybrid, and FAISS for scale, all updated incrementally (one embedding per stored memory); optional vector compression (about 7.7x smaller than float32, measured) |
| **Embedding providers** | Ollama and sentence-transformers locally; OpenAI, Snowflake Cortex, Cohere and Voyage AI as services |
| **Integrations** | an MCP server for Claude Code, a multi-tenant SMCP server that accepts federated requests with delegation chains, CrewAI and LangGraph adapters |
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
`pip install zettelkasten-memory[secure]`.

## Documentation

The [complete guide](docs/guide.md) covers installation options, backends, embedding providers,
vector compression, the security features, the MCP and SMCP servers, the framework adapters,
configuration and development.

## Contact and license

[MIT](LICENSE) © [Kevin Keller](https://kevinkeller.org). Contact: [kevinkeller.org/contact](https://kevinkeller.org/contact/).
