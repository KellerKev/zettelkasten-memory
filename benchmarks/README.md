# Benchmarks

Measurements behind the defaults documented in
[How search ranks](../docs/guide.md#how-search-ranks) and the answer accuracy in
[How well it answers](../docs/guide.md#how-well-it-answers). Results from the runs
quoted there are in `results/`.

## Retrieval (`retrieval.py`)

Each conversation turn is stored as a memory and each question searched; a
question names its evidence turns, so retrieval is scored without an LLM
(recall@k, hit@k, MRR).

- **LoCoMo**: 10 long conversations. The adversarial category (questions
  about things never said) has no evidence and is skipped: 1,540 questions.
- **LongMemEval** (cleaned `_s` split): every question has its own haystack
  of about 48 user/assistant sessions (about 490 turns), so each question is
  its own store. Evidence is the turns flagged `has_answer`;
  `session_recall@k` also scores the sessions holding the answer. The 30
  abstention questions are skipped: 470 questions.

```bash
curl -LO https://raw.githubusercontent.com/snap-research/locomo/main/data/locomo10.json
curl -LO https://huggingface.co/datasets/xiaowu0162/longmemeval-cleaned/resolve/main/longmemeval_s_cleaned.json
ollama pull nomic-embed-text

# the current defaults
pixi run -e dev python benchmarks/retrieval.py --data locomo10.json \
    --config tfidf --config embedding --config hybrid --search-limit 10

# with the local cross-encoder (needs sentence-transformers in the environment)
pixi run -e dev python benchmarks/retrieval.py --data locomo10.json \
    --config hybrid/rerank --search-limit 10

# LongMemEval: same configs (about 230k distinct turns to embed once, ~40 min
# with nomic-embed-text on a laptop GPU; cached afterwards)
pixi run -e dev python benchmarks/retrieval.py --data longmemeval_s_cleaned.json \
    --config tfidf --config embedding --config hybrid --config hybrid/rerank --search-limit 10

# tune on conversations 1-5, check on 6-10
... --limit 5      # tuning half
... --start 5      # held-out half
```

Config names compose: `hybrid/k10/tw0.5/rerank/depth30`, `embedding/flat`
(ranking weights off), `embedding/flat/impnoise/imp0.25` (random importance at
weight 0.25), `tfidf/legacy` (0.10's link settings, connection weight and fusion, but under
the current ranking formula; the true 0.10 numbers are in
`results/locomo-retrieval-heldout-0.10-defaults.json`),
... see `parse_config` in `retrieval.py`. Embeddings are cached in SQLite
(`--cache`), so sweeps embed each text once.

## Size and speed (`scaling.py`)

```bash
pixi run -e dev python benchmarks/scaling.py --sizes 1000 5000 20000
pixi run -e dev python benchmarks/scaling.py --sizes 1000 5000 20000 --persistence
```

Uses a hashing stand-in for the embedding model, so the times are zettel's
own: indexing, linking, scoring, saving.

## Answers (`qa.py`)

Retrieval plus an LLM answering, graded by an LLM judge (CORRECT / WRONG
against the gold answer) and token F1. Every method answers the same
questions with the same reader:

| method | what the reader gets |
|---|---|
| `zettel:<config>[:k<N>]` | one zettel search, top N memories (default 10) |
| `zettel-agent:<config>` | a `memory_search` tool, called as often as it likes (at most 8 rounds) |
| `zettel-prefetch-agent:<config>` | the same, with one search's top 10 already in its first message |
| `files` | the conversation as one text file per session, `grep` and `read_file` tools, no vectors |
| `full` | the whole conversation (LoCoMo only) |

```bash
ollama pull qwen4:35b-a3b
pixi run -e dev python benchmarks/qa.py --data locomo10.json --per-conv 50 \
    --method zettel:tfidf --method zettel:hybrid --method zettel:hybrid/rerank \
    --method zettel-agent:hybrid/rerank --method zettel-prefetch-agent:hybrid/rerank \
    --method files --method full --json qa-locomo.json

pixi run -e dev python benchmarks/qa.py --data longmemeval_s_cleaned.json --sample 200 \
    --method zettel:tfidf --method zettel:hybrid --method zettel:hybrid/rerank \
    --method zettel-agent:hybrid/rerank --method zettel-prefetch-agent:hybrid/rerank \
    --method files --json qa-lme.json
```

Any OpenAI-compatible endpoint works as reader and judge:
`--api openai --llm-url https://host/v1 --llm-model NAME --api-key-env KEY_VAR`;
`--judge-model` grades with a different model. LLM calls are cached in SQLite
(`--llm-cache`), so an interrupted run resumes and re-grading is free. The
results file keeps every question, response and verdict.

The question samples are fixed by `--seed` (default 0), so methods are
compared on the same questions. When Ollama cannot parse a tool call the
model made, it answers HTTP 500; the agent is told and loses that step
(counted as `malformed_tool_calls`).

## Not measured here

LongMemEval-M (about 1.5M tokens of history per question), a second reader
model, and recency (every benchmark memory is equally old).
