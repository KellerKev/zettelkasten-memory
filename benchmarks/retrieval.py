"""Retrieval benchmark: does search return the memories that answer a question?

Datasets whose questions name their evidence can be scored without an LLM:
each conversation turn is stored as a memory, each question is searched, and
we check whether the evidence turns come back. Metrics per question, averaged:

- ``recall@k``: share of the evidence turns found in the top k
- ``hit@k``: 1 if any evidence turn is in the top k
- ``mrr``: 1 / rank of the first evidence turn (0 if not in the top 50)

Datasets
--------
- ``locomo``: LoCoMo (Maharana et al., 2024), 10 long conversations, 5,882
  turns, 1,986 questions with evidence turn ids. The adversarial category (5,
  questions about things never said) is skipped: it has no evidence to find.
  Get it with::

      curl -LO https://raw.githubusercontent.com/snap-research/locomo/main/data/locomo10.json

- ``longmemeval``: LongMemEval (Wu et al., 2025), cleaned ``_s`` split, 500
  questions, each with its own haystack of about 48 user/assistant sessions.
  Each question is its own store; evidence is the turns flagged
  ``has_answer``, and ``session_recall@k`` scores the answer sessions. The 30
  abstention questions are skipped: 470 remain. Get it with::

      curl -LO https://huggingface.co/datasets/xiaowu0162/longmemeval-cleaned/resolve/main/longmemeval_s_cleaned.json

Usage
-----
::

    pixi run -e dev python benchmarks/retrieval.py --data locomo10.json \\
        --config tfidf --config embedding --config hybrid --provider ollama

Embeddings are cached in an SQLite file (``--cache``), so sweeps re-embed
nothing. Results print as a table and, with ``--json``, are written out.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sqlite3
import statistics
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from zettelkasten_memory import ZettelMemory  # noqa: E402
from zettelkasten_memory.backends import (  # noqa: E402
    EmbeddingBackend,
    HybridBackend,
    TfidfBackend,
)

# LoCoMo's numeric categories; LongMemEval's question types are names already
CATEGORY_NAMES = {1: "multi-hop", 2: "temporal", 3: "open-domain", 4: "single-hop"}


# ------------------------------------------------------------------
# data
# ------------------------------------------------------------------


@dataclass
class Conversation:
    id: str
    memories: list[tuple[str, str]]  # (key, text)
    queries: list[tuple[str, list[str], Any]]  # (question, evidence keys, category)
    answers: list[str] = field(default_factory=list)  # gold answer per query
    # session of each memory key; with query_groups (the sessions holding
    # each query's answer) evaluate also scores session-level recall
    group_of: dict[str, str] = field(default_factory=dict)
    query_groups: list[list[str]] = field(default_factory=list)
    query_dates: list[str] = field(default_factory=list)  # "today" per query, if given


def load_locomo(path: str | Path, limit: int | None = None) -> list[Conversation]:
    data = json.loads(Path(path).read_text())
    out: list[Conversation] = []
    for sample in data[:limit] if limit else data:
        conv = sample["conversation"]
        memories: list[tuple[str, str]] = []
        n = 1
        while f"session_{n}" in conv:
            when = conv.get(f"session_{n}_date_time", "")
            for turn in conv[f"session_{n}"]:
                text = f"[{when}] {turn['speaker']}: {turn['text']}"
                if turn.get("blip_caption"):
                    text += f" (shares a photo: {turn['blip_caption']})"
                memories.append((turn["dia_id"], text))
            n += 1
        keys = {k for k, _ in memories}
        queries, answers = [], []
        for qa in sample["qa"]:
            cat = qa.get("category")
            evidence = [e for e in qa.get("evidence", []) if e in keys]
            if cat == 5 or not evidence:
                continue
            queries.append((qa["question"], evidence, cat))
            answers.append(str(qa.get("answer", "")))
        group_of = {k: k.split(":")[0] for k in keys}
        out.append(Conversation(sample["sample_id"], memories, queries, answers, group_of))
    return out


def load_longmemeval(path: str | Path, limit: int | None = None) -> list[Conversation]:
    """LongMemEval (Wu et al., 2025), the cleaned ``_s`` split: 500 questions,
    each with its own haystack of about 48 chat sessions (about 490 turns).
    Every question becomes one store. Evidence is the turns flagged
    ``has_answer``; the sessions named in ``answer_session_ids`` give the
    session-level score. The 30 abstention questions (``_abs``) have no
    evidence and are skipped."""
    data = json.loads(Path(path).read_text())
    out: list[Conversation] = []
    for item in data:
        if item["question_id"].endswith("_abs"):
            continue
        memories: list[tuple[str, str]] = []
        group_of: dict[str, str] = {}
        evidence: list[str] = []
        for sid, date, session in zip(
            item["haystack_session_ids"], item["haystack_dates"], item["haystack_sessions"]
        ):
            for i, turn in enumerate(session):
                key = f"{sid}:{i}"
                text = f"[{date}] {turn['role']}: {turn['content']}"
                # a handful of pasted documents exceed the default 64 KB limit
                memories.append((key, text.encode()[:60000].decode(errors="ignore")))
                group_of[key] = sid
                if turn.get("has_answer"):
                    evidence.append(key)
        out.append(
            Conversation(
                item["question_id"],
                memories,
                [(item["question"], evidence, item["question_type"])],
                [str(item["answer"])],
                group_of,
                [list(item["answer_session_ids"])],
                [item["question_date"]],
            )
        )
        if limit and len(out) >= limit:
            break
    return out


def load_dataset(path: str | Path) -> list[Conversation]:
    """LoCoMo or LongMemEval, told apart by their shape."""
    with open(path) as f:
        head = f.read(4096)
    return load_longmemeval(path) if '"question_id"' in head else load_locomo(path)


# ------------------------------------------------------------------
# cached embeddings
# ------------------------------------------------------------------


class CachedEmbed:
    """Wrap an embedding function with a persistent text -> vector cache."""

    def __init__(self, embed_fn: Callable[[list[str]], Any], path: str | Path, model: str):
        self._fn = embed_fn
        # several benchmark processes may share one cache: wait for the lock
        self._db = sqlite3.connect(str(path), timeout=600)
        self._db.execute("CREATE TABLE IF NOT EXISTS v (k TEXT PRIMARY KEY, dim INT, b BLOB)")
        self._model = model
        self.calls = 0

    def _key(self, text: str) -> str:
        return hashlib.sha256(f"{self._model}\0{text}".encode()).hexdigest()

    def __call__(self, texts: list[str]) -> np.ndarray:
        keys = [self._key(t) for t in texts]
        found: dict[str, np.ndarray] = {}
        for i in range(0, len(keys), 500):
            chunk = keys[i : i + 500]
            q = f"SELECT k, dim, b FROM v WHERE k IN ({','.join('?' * len(chunk))})"
            for k, dim, b in self._db.execute(q, chunk):
                found[k] = np.frombuffer(b, dtype=np.float32).reshape(dim)
        missing = [t for t, k in zip(texts, keys) if k not in found]
        if missing:
            uniq = list(dict.fromkeys(missing))
            for i in range(0, len(uniq), 64):
                batch = uniq[i : i + 64]
                vecs = np.asarray(self._fn(batch), dtype=np.float32)
                self.calls += 1
                rows = []
                for t, v in zip(batch, vecs):
                    k = self._key(t)
                    found[k] = v
                    rows.append((k, int(v.shape[0]), v.tobytes()))
                self._db.executemany("INSERT OR REPLACE INTO v VALUES (?,?,?)", rows)
                self._db.commit()
        return np.vstack([found[k] for k in keys])


# ------------------------------------------------------------------
# configurations
# ------------------------------------------------------------------


@dataclass
class Config:
    name: str
    backend: str  # tfidf | embedding | hybrid
    memory_kwargs: dict[str, Any] = field(default_factory=dict)
    search_kwargs: dict[str, Any] = field(default_factory=dict)
    backend_kwargs: dict[str, Any] = field(default_factory=dict)
    rerank: bool = False
    # sensitivity tests: give memories importance / last-access times that
    # carry no information about relevance, to measure what a weight costs
    # when the signal is noise
    random_importance: bool = False
    informative_importance: bool = False
    random_access_days: float = 0.0


def make_backend(cfg: Config, embed):
    if cfg.backend == "tfidf":
        return TfidfBackend(**cfg.backend_kwargs)
    if cfg.backend == "embedding":
        return EmbeddingBackend(embed_fn=embed, **cfg.backend_kwargs)
    if cfg.backend == "hybrid":
        return HybridBackend(embed_fn=embed, **cfg.backend_kwargs)
    raise ValueError(cfg.backend)


# ------------------------------------------------------------------
# evaluation
# ------------------------------------------------------------------


def evaluate(
    convs: list[Conversation], cfg: Config, embed, ks=(1, 5, 10), depth: int = 50, reranker=None
) -> dict[str, Any]:
    per_cat: dict[int, list[dict[str, float]]] = {}
    rows: list[dict[str, float]] = []
    t_add = t_search = 0.0
    n_mem = n_q = 0
    links: list[int] = []
    pair_total = [0, 0]  # evidence pairs of multi-evidence questions, of which linked
    for conv in convs:
        mem = ZettelMemory(
            backend=make_backend(cfg, embed),
            reranker=reranker if cfg.rerank else None,
            **cfg.memory_kwargs,
        )
        key_of: dict[str, str] = {}
        rng = np.random.default_rng(0)
        gold_keys = {e for _q, ev, _c in conv.queries for e in ev}
        t0 = time.perf_counter()
        for key, text in conv.memories:
            if cfg.informative_importance:
                # evidence turns lean important: U(0.5, 1) against U(0, 1)
                imp = float(rng.uniform(0.5, 1.0) if key in gold_keys else rng.uniform(0.0, 1.0))
            elif cfg.random_importance:
                imp = float(rng.uniform(0.0, 1.0))
            else:
                imp = 0.5
            key_of[mem.add(text, importance=imp).id] = key
        t_add += time.perf_counter() - t0
        if cfg.random_access_days:
            now = time.time()
            for z in mem._zettels.values():
                z.accessed_at = now - float(rng.uniform(0, cfg.random_access_days)) * 86400
        n_mem += len(conv.memories)
        links.extend(len(z.connections) for z in mem._zettels.values())
        zid_of = {v: k for k, v in key_of.items()}
        for _q, evidence, _c in conv.queries:
            ev = [zid_of[e] for e in evidence if e in zid_of]
            for i in range(len(ev)):
                for j in range(i + 1, len(ev)):
                    pair_total[0] += 1
                    if ev[j] in mem._zettels[ev[i]].connections:
                        pair_total[1] += 1
        t0 = time.perf_counter()
        for qi, (question, evidence, cat) in enumerate(conv.queries):
            results = mem.search(question, limit=depth, record_access=False, **cfg.search_kwargs)
            ranked = [key_of[r.zettel.id] for r in results]
            gold = set(evidence)
            row: dict[str, float] = {}
            for k in ks:
                top = set(ranked[:k])
                row[f"recall@{k}"] = len(gold & top) / len(gold)
                row[f"hit@{k}"] = 1.0 if gold & top else 0.0
            if conv.query_groups:
                sessions = set(conv.query_groups[qi])
                for k in ks:
                    found = {conv.group_of[key] for key in ranked[:k]}
                    row[f"session_recall@{k}"] = len(sessions & found) / len(sessions)
            first = next((i for i, key in enumerate(ranked) if key in gold), None)
            row["mrr"] = 0.0 if first is None else 1.0 / (first + 1)
            rows.append(row)
            per_cat.setdefault(cat, []).append(row)
        t_search += time.perf_counter() - t0
        n_q += len(conv.queries)

    def avg(rs: list[dict[str, float]]) -> dict[str, float]:
        return {m: round(statistics.fmean(r[m] for r in rs), 4) for m in rs[0]}

    return {
        "config": cfg.name,
        "queries": n_q,
        "memories": n_mem,
        "overall": avg(rows),
        "by_category": {
            CATEGORY_NAMES.get(c, str(c)): avg(rs)
            for c, rs in sorted(per_cat.items(), key=lambda kv: str(kv[0]))
        },
        "avg_links": round(statistics.fmean(links), 2) if links else 0,
        # how many evidence pairs (turns one question needs together) are linked
        "evidence_pairs_linked": round(pair_total[1] / pair_total[0], 4) if pair_total[0] else 0,
        "ms_per_add": round(1000 * t_add / max(1, n_mem), 2),
        "ms_per_search": round(1000 * t_search / max(1, n_q), 2),
    }


def builtin_configs() -> dict[str, Config]:
    """The plain backends with the current defaults; anything else is built
    from its name by parse_config."""
    return {b: Config(b, b) for b in ("tfidf", "embedding", "hybrid")}


def parse_config(name: str) -> Config:
    """Build a config from a name like ``hybrid/k10/tw0.25/noconn/rerank``.

    First token: tfidf | embedding | hybrid. Then any of:
    ``legacy`` the 0.10 link settings, connection weight and hybrid fusion
    (under the current additive ranking formula), ``k<int>`` RRF constant, ``tw<float>`` TF-IDF weight in the fusion,
    ``noconn`` connection weight 0, ``flat`` all ranking weights 0,
    ``imp<float>`` / ``rec<float>`` importance / recency weight,
    ``auto<z>`` auto links at z with max 10, ``rerank``, ``depth<int>`` rerank
    depth, ``impnoise`` random importance, ``recnoise`` random access times
    over 60 days.
    """
    from zettelkasten_memory.core import Ranking

    parts = name.split("/")
    cfg = Config(name, parts[0])
    rk: dict[str, Any] = {}
    for tok in parts[1:]:
        if tok == "legacy":  # the defaults before 0.11
            cfg.memory_kwargs.update(connection_threshold=0.25, max_links=None)
            rk["connection_weight"] = 0.1
            if cfg.backend == "hybrid":
                cfg.backend_kwargs.update(rrf_k=60, tfidf_weight=1.0)
        elif tok == "flat":
            rk.update(importance_weight=0.0, recency_weight=0.0, connection_weight=0.0)
        elif tok == "noconn":
            rk["connection_weight"] = 0.0
        elif tok.startswith("imp") and tok not in ("impnoise", "impinfo"):
            rk["importance_weight"] = float(tok[3:])
        elif tok.startswith("rec") and tok != "recnoise":
            rk["recency_weight"] = float(tok[3:])
        elif tok.startswith("tw"):
            cfg.backend_kwargs["tfidf_weight"] = float(tok[2:])
        elif tok.startswith("k"):
            cfg.backend_kwargs["rrf_k"] = int(tok[1:])
        elif tok.startswith("auto"):
            cfg.memory_kwargs.update(connection_threshold=None, link_z=float(tok[4:]), max_links=10)
        elif tok == "rerank":
            cfg.rerank = True
        elif tok.startswith("depth"):
            cfg.memory_kwargs["rerank_depth"] = int(tok[5:])
        elif tok == "impnoise":
            cfg.random_importance = True
        elif tok == "impinfo":
            cfg.informative_importance = True
        elif tok == "recnoise":
            cfg.random_access_days = 60.0
        else:
            raise ValueError(f"unknown config token {tok!r} in {name!r}")
    if rk:
        cfg.memory_kwargs["ranking"] = Ranking(**rk)
    return cfg


def print_table(
    results: list[dict[str, Any]],
    metric_cols=("recall@5", "recall@10", "hit@10", "mrr"),
    header: bool = True,
):
    if results and "session_recall@10" in results[0]["overall"]:
        metric_cols = (*metric_cols, "session_recall@5", "session_recall@10")
    head = f"{'config':28s} " + " ".join(f"{m.replace('session_', 's.'):>9s}" for m in metric_cols)
    head += f" {'links':>6s} {'ev.pairs':>8s} {'ms/add':>7s} {'ms/q':>6s}"
    if header:
        print(head)
        print("-" * len(head))
    for r in results:
        o = r["overall"]
        line = f"{r['config']:28s} " + " ".join(f"{o[m]:9.3f}" for m in metric_cols)
        line += f" {r['avg_links']:6.1f} {r['evidence_pairs_linked']:8.3f}"
        line += f" {r['ms_per_add']:7.1f} {r['ms_per_search']:6.1f}"
        print(line)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--data", required=True, help="locomo10.json or longmemeval_s_cleaned.json")
    ap.add_argument("--config", action="append", default=[], help="named config (repeatable)")
    ap.add_argument("--provider", default="ollama")
    ap.add_argument("--model", default=None)
    ap.add_argument("--cache", default="embeddings-cache.sqlite")
    ap.add_argument(
        "--start",
        type=int,
        default=0,
        help="skip the first N conversations (LongMemEval: questions)",
    )
    ap.add_argument("--limit", type=int, default=None, help="use N conversations (questions)")
    ap.add_argument("--json", default=None, help="write results here")
    ap.add_argument(
        "--search-limit",
        type=int,
        default=50,
        help="results asked per question (rerank depth is max(depth, this))",
    )
    ap.add_argument("--reranker", default="cross-encoder")
    ap.add_argument("--rerank-model", default=None)
    args = ap.parse_args(argv)

    convs = load_dataset(args.data)[args.start : (args.start + args.limit) if args.limit else None]
    configs = builtin_configs()
    chosen = [
        configs[c] if c in configs else parse_config(c)
        for c in (args.config or ["tfidf", "embedding", "hybrid"])
    ]
    embed = None
    if any(c.backend != "tfidf" for c in chosen):
        from zettelkasten_memory.providers import get_provider

        kwargs = {"model": args.model} if args.model else {}
        fn = get_provider(args.provider, **kwargs)
        embed = CachedEmbed(fn, args.cache, f"{args.provider}:{args.model or 'default'}")
    reranker = None
    if any(c.rerank for c in chosen):
        from zettelkasten_memory.rerank import get_reranker

        reranker = get_reranker(
            args.reranker, **({"model": args.rerank_model} if args.rerank_model else {})
        )
    results = []
    for c in chosen:
        r = evaluate(convs, c, embed, reranker=reranker, depth=args.search_limit)
        results.append(r)
        print_table([r], header=len(results) == 1)
        sys.stdout.flush()
    if args.json:
        Path(args.json).write_text(json.dumps(results, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
