# Benchmarks

Measurements behind the defaults documented in
[How search ranks](../docs/guide.md#how-search-ranks). Results from the runs
quoted there are in `results/`.

## Retrieval on LoCoMo (`retrieval.py`)

Each conversation turn is stored as a memory and each question searched; a
question names its evidence turns, so retrieval is scored without an LLM
(recall@k, hit@k, MRR). The adversarial category (questions about things
never said) has no evidence and is skipped: 1,540 questions remain.

```bash
curl -LO https://raw.githubusercontent.com/snap-research/locomo/main/data/locomo10.json
ollama pull nomic-embed-text

# the current defaults
pixi run -e dev python benchmarks/retrieval.py --data locomo10.json \
    --config tfidf --config embedding --config hybrid --search-limit 10

# with the local cross-encoder (needs sentence-transformers in the environment)
pixi run -e dev python benchmarks/retrieval.py --data locomo10.json \
    --config hybrid/rerank --search-limit 10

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

## Not measured here (yet)

End-to-end answer accuracy (retrieval plus an LLM answering), LongMemEval,
and a plain-files baseline are the next step.
