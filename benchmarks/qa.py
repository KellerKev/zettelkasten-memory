"""End-to-end question answering: retrieval plus an LLM reading what came back.

Retrieval scores (``retrieval.py``) say whether the right memories were found;
this says whether an LLM then answers correctly, and what that costs in
context. Every method answers the same questions with the same reader model:

- ``zettel:<config>[:k<N>]``: search zettel once (``<config>`` as in
  ``retrieval.py``, e.g. ``hybrid/rerank``), put the top N memories (default
  10) in the prompt, answer.
- ``full``: the whole conversation in the prompt. LoCoMo only (about 20-26k
  tokens per conversation); LongMemEval-S haystacks are about 115k tokens.
- ``files``: an agent with plain files and no vectors. Each session is a text
  file, one line per turn; the tools are ``grep`` (regex over all files) and
  ``read_file`` (a line range). After Letta's "is a filesystem all you need"
  result, without its semantic file search.
- ``zettel-agent:<config>``: the same agent loop with one tool,
  ``memory_search``, backed by zettel.
- ``zettel-prefetch-agent:<config>[:k<N>]``: the zettel agent, with one
  search's top N already in its first message (what a memory hook injects).

Grading: an LLM judge (CORRECT / WRONG against the gold answer, generous about
wording and date format) and LoCoMo's token F1. Every LLM call is cached in
SQLite (``--llm-cache``), so reruns and re-grading are free.

The reader and judge are any Ollama model (``--api ollama``, thinking off) or
any OpenAI-compatible chat endpoint (``--api openai --llm-url ...``; key from
``--api-key-env``)::

    pixi run -e dev python benchmarks/qa.py --data locomo10.json --per-conv 50 \\
        --method full --method files --method zettel:hybrid/rerank \\
        --llm-model qwen4:35b-a3b --json qa-locomo.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import re
import sqlite3
import statistics
import string
import sys
import time
import urllib.error
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))

from retrieval import (  # noqa: E402
    CATEGORY_NAMES,
    CachedEmbed,
    Conversation,
    builtin_configs,
    load_dataset,
    make_backend,
    parse_config,
)

from zettelkasten_memory import ZettelMemory  # noqa: E402

# ------------------------------------------------------------------
# LLM client (Ollama native or OpenAI-compatible), cached
# ------------------------------------------------------------------


@dataclass
class Reply:
    content: str
    tool_calls: list[dict[str, Any]]  # {"id", "name", "arguments": dict}
    prompt_tokens: int
    completion_tokens: int
    seconds: float


class LLM:
    def __init__(
        self,
        model: str,
        *,
        api: str = "ollama",
        url: str | None = None,
        api_key_env: str | None = None,
        cache: str | Path = "llm-cache.sqlite",
        num_ctx: int = 65536,
        timeout: float = 900.0,
    ) -> None:
        self.model, self.api, self.num_ctx, self.timeout = model, api, num_ctx, timeout
        self.url = (url or ("http://localhost:11434" if api == "ollama" else "")).rstrip("/")
        if not self.url:
            raise ValueError("--llm-url is required with --api openai")
        self.api_key_env = api_key_env
        self._db = sqlite3.connect(str(cache), timeout=600)
        self._db.execute("CREATE TABLE IF NOT EXISTS r (k TEXT PRIMARY KEY, v TEXT)")
        self.calls = 0

    def chat(
        self, messages: list[dict], tools: list[dict] | None = None, max_tokens: int = 200
    ) -> Reply:
        key = hashlib.sha256(
            json.dumps(
                [self.api, self.model, self.num_ctx, max_tokens, messages, tools], sort_keys=True
            ).encode()
        ).hexdigest()
        row = self._db.execute("SELECT v FROM r WHERE k=?", (key,)).fetchone()
        if row:
            return Reply(**json.loads(row[0]))
        t0 = time.perf_counter()
        reply = (
            self._ollama(messages, tools, max_tokens)
            if self.api == "ollama"
            else self._openai(messages, tools, max_tokens)
        )
        reply.seconds = round(time.perf_counter() - t0, 3)
        self.calls += 1
        self._db.execute("INSERT OR REPLACE INTO r VALUES (?,?)", (key, json.dumps(reply.__dict__)))
        self._db.commit()
        return reply

    def _post(self, url: str, body: dict, headers: dict | None = None) -> dict:
        import urllib.error
        import urllib.request

        h = {"Content-Type": "application/json", **(headers or {})}
        req = urllib.request.Request(url, data=json.dumps(body).encode(), headers=h)
        for attempt in range(3):
            try:
                with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                    return json.loads(resp.read())
            except urllib.error.HTTPError as exc:
                # at temperature 0 a server-side failure repeats; only retry
                # the transient kinds
                if exc.code not in (502, 503, 504) or attempt == 2:
                    raise
                time.sleep(2 + 4 * attempt)
            except OSError:
                if attempt == 2:
                    raise
                time.sleep(2 + 4 * attempt)
        raise AssertionError("unreachable")

    def _ollama(self, messages, tools, max_tokens) -> Reply:
        body: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "stream": False,
            "think": False,
            "options": {"temperature": 0, "num_ctx": self.num_ctx, "num_predict": max_tokens},
        }
        if tools:
            body["tools"] = [{"type": "function", "function": t} for t in tools]
        data = self._post(f"{self.url}/api/chat", body)
        msg = data.get("message", {})
        calls = [
            {
                "id": f"call_{i}",
                "name": c["function"]["name"],
                "arguments": c["function"].get("arguments") or {},
            }
            for i, c in enumerate(msg.get("tool_calls") or [])
        ]
        return Reply(
            msg.get("content") or "",
            calls,
            int(data.get("prompt_eval_count") or 0),
            int(data.get("eval_count") or 0),
            0.0,
        )

    def _openai(self, messages, tools, max_tokens) -> Reply:
        headers = {}
        if self.api_key_env:
            key = os.environ.get(self.api_key_env)
            if not key:
                raise RuntimeError(f"{self.api_key_env} is not set")
            headers["Authorization"] = f"Bearer {key}"
        body: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "temperature": 0,
            "max_tokens": max_tokens,
        }
        if tools:
            body["tools"] = [{"type": "function", "function": t} for t in tools]
        data = self._post(f"{self.url}/chat/completions", body, headers)
        msg = data["choices"][0]["message"]
        calls = []
        for c in msg.get("tool_calls") or []:
            try:
                args = json.loads(c["function"].get("arguments") or "{}")
            except json.JSONDecodeError:
                args = {}
            calls.append({"id": c.get("id", ""), "name": c["function"]["name"], "arguments": args})
        usage = data.get("usage") or {}
        return Reply(
            msg.get("content") or "",
            calls,
            int(usage.get("prompt_tokens") or 0),
            int(usage.get("completion_tokens") or 0),
            0.0,
        )

    # message shapes differ for tool calls and results
    def assistant_message(self, reply: Reply) -> dict:
        if self.api == "ollama":
            return {
                "role": "assistant",
                "content": reply.content,
                "tool_calls": [
                    {"function": {"name": c["name"], "arguments": c["arguments"]}}
                    for c in reply.tool_calls
                ],
            }
        return {
            "role": "assistant",
            "content": reply.content or None,
            "tool_calls": [
                {
                    "id": c["id"],
                    "type": "function",
                    "function": {"name": c["name"], "arguments": json.dumps(c["arguments"])},
                }
                for c in reply.tool_calls
            ],
        }

    def tool_message(self, call: dict, content: str) -> dict:
        if self.api == "ollama":
            return {"role": "tool", "tool_name": call["name"], "content": content}
        return {"role": "tool", "tool_call_id": call["id"], "content": content}


# ------------------------------------------------------------------
# prompts and grading
# ------------------------------------------------------------------

ANSWER_RULES = (
    "Lines begin with the date they were written, in brackets: work out relative "
    "dates ('yesterday', 'last week', 'two years ago') from that date. Answer with a "
    "short phrase (a name, a date, a number, or a few words), no explanation. If the "
    "answer is not there, give your best guess."
)


def subject(dataset: str) -> str:
    if dataset == "longmemeval":
        return "the user's earlier chats with an AI assistant"
    return "a long conversation between two people that took place over many sessions"


def question_block(conv: Conversation, qi: int) -> str:
    today = f"Today is {conv.query_dates[qi]}.\n" if conv.query_dates else ""
    return f"{today}Question: {conv.queries[qi][0]}"


JUDGE_SYSTEM = (
    "You grade answers to questions about a conversation. You get the question, the "
    "gold answer and a response. Reply CORRECT if the response gives the same answer "
    "as the gold answer: wording may differ; a date or period counts if it is the same "
    "one in another format; for a list, the gold items must be there. Otherwise reply "
    "WRONG. Reply with one word."
)


def judge(llm: LLM, question: str, gold: str, response: str) -> bool:
    r = llm.chat(
        [
            {"role": "system", "content": JUDGE_SYSTEM},
            {
                "role": "user",
                "content": f"Question: {question}\nGold answer: {gold}\nResponse: {response}",
            },
        ],
        max_tokens=5,
    )
    return "CORRECT" in r.content.upper() and "INCORRECT" not in r.content.upper()


def _normalize(text: str) -> list[str]:
    text = text.lower()
    text = "".join(ch for ch in text if ch not in set(string.punctuation))
    text = re.sub(r"\b(a|an|the|and)\b", " ", text)
    return text.split()


def token_f1(prediction: str, gold: str) -> float:
    p, g = _normalize(prediction), _normalize(gold)
    common = Counter(p) & Counter(g)
    same = sum(common.values())
    if not same:
        return 0.0
    precision, recall = same / len(p), same / len(g)
    return 2 * precision * recall / (precision + recall)


# ------------------------------------------------------------------
# methods
# ------------------------------------------------------------------


def conversation_lines(conv: Conversation) -> dict[str, list[str]]:
    """Session -> its turns as single lines, in order."""
    sessions: dict[str, list[str]] = {}
    for key, text in conv.memories:
        sessions.setdefault(conv.group_of.get(key, "all"), []).append(
            " ".join(text.split())  # one turn, one line
        )
    return sessions


class Method:
    name: str

    def prepare(self, conv: Conversation) -> None: ...

    def answer(self, conv: Conversation, qi: int) -> tuple[str, list[Reply]]:
        raise NotImplementedError


class FullContext(Method):
    def __init__(self, llm: LLM, dataset: str):
        self.name, self.llm, self.dataset = "full", llm, dataset

    def answer(self, conv, qi):
        lines = "\n".join(line for ls in conversation_lines(conv).values() for line in ls)
        system = (
            f"You answer questions about {subject(self.dataset)}. {ANSWER_RULES}\n\n"
            f"The whole conversation:\n{lines}"
        )
        r = self.llm.chat(
            [
                {"role": "system", "content": system},
                {"role": "user", "content": question_block(conv, qi)},
            ]
        )
        return r.content, [r]


class ZettelRetrieve(Method):
    def __init__(self, llm: LLM, dataset: str, config: str, k: int, embed, reranker):
        self.llm, self.dataset, self.k = llm, dataset, k
        self.cfg = builtin_configs().get(config) or parse_config(config)
        self.embed, self.reranker = embed, reranker
        self.name = f"zettel:{config}:k{k}"
        self._conv_id: str | None = None
        self.mem: ZettelMemory | None = None

    def prepare(self, conv):
        if self._conv_id == conv.id:
            return
        self.mem = ZettelMemory(
            backend=make_backend(self.cfg, self.embed),
            reranker=self.reranker if self.cfg.rerank else None,
            max_zettels=len(conv.memories) + 1,
            **self.cfg.memory_kwargs,
        )
        for _key, text in conv.memories:
            self.mem.add(text)
        self._conv_id = conv.id

    def search(self, query: str, limit: int) -> list[str]:
        assert self.mem is not None
        found = self.mem.search(query, limit=limit, record_access=False, **self.cfg.search_kwargs)
        return [r.zettel.content for r in found]

    def answer(self, conv, qi):
        memories = self.search(conv.queries[qi][0], self.k)
        listing = "\n".join(f"- {' '.join(m.split())}" for m in memories)
        system = (
            f"You answer questions about {subject(self.dataset)}, using memories retrieved "
            f"from it. {ANSWER_RULES}"
        )
        user = f"Memories:\n{listing}\n\n{question_block(conv, qi)}"
        r = self.llm.chat(
            [{"role": "system", "content": system}, {"role": "user", "content": user}]
        )
        return r.content, [r]


AGENT_STEPS = 8


class Agent(Method):
    """A tool loop: the model searches until it answers, at most AGENT_STEPS
    rounds, then is asked for its answer."""

    tools: list[dict]

    def __init__(self, llm: LLM, dataset: str):
        self.llm, self.dataset = llm, dataset

    def system(self, conv: Conversation) -> str:
        raise NotImplementedError

    def run_tool(self, name: str, args: dict) -> str:
        raise NotImplementedError

    def first_message(self, conv: Conversation, qi: int) -> str:
        return question_block(conv, qi)

    def answer(self, conv, qi):
        messages = [
            {"role": "system", "content": self.system(conv)},
            {"role": "user", "content": self.first_message(conv, qi)},
        ]
        replies: list[Reply] = []
        self.malformed = 0
        for _ in range(AGENT_STEPS):
            try:
                r = self.llm.chat(messages, tools=self.tools, max_tokens=300)
            except urllib.error.HTTPError as exc:
                # Ollama answers 500 when it cannot parse the model's tool
                # call; tell the model, as an agent harness would, at the
                # cost of a step
                if exc.code != 500:
                    raise
                self.malformed += 1
                messages.append(
                    {
                        "role": "user",
                        "content": "Your last tool call could not be parsed. "
                        "Call a tool again with valid arguments, or give the answer.",
                    }
                )
                continue
            replies.append(r)
            if not r.tool_calls:
                return r.content, replies
            messages.append(self.llm.assistant_message(r))
            for call in r.tool_calls:
                try:
                    out = self.run_tool(call["name"], call["arguments"])
                except Exception as exc:  # a bad argument is the model's problem to fix
                    out = f"error: {exc}"
                messages.append(self.llm.tool_message(call, out[:12000]))
        messages.append({"role": "user", "content": "Give your final short answer now."})
        r = self.llm.chat(messages)
        replies.append(r)
        return r.content, replies


class FilesAgent(Agent):
    tools = [
        {
            "name": "grep",
            "description": "Search all session files with a case-insensitive regular "
            "expression. Returns matching lines as file:line: text (at most 40).",
            "parameters": {
                "type": "object",
                "properties": {"pattern": {"type": "string"}},
                "required": ["pattern"],
            },
        },
        {
            "name": "read_file",
            "description": "Read lines start..end (1-based, at most 80 lines) of a session file.",
            "parameters": {
                "type": "object",
                "properties": {
                    "name": {"type": "string"},
                    "start": {"type": "integer"},
                    "end": {"type": "integer"},
                },
                "required": ["name"],
            },
        },
    ]

    def __init__(self, llm, dataset):
        super().__init__(llm, dataset)
        self.name = "files"
        self.files: dict[str, list[str]] = {}
        self._conv_id: str | None = None

    def prepare(self, conv):
        if self._conv_id == conv.id:
            return
        sessions = conversation_lines(conv)
        self.files = {f"session_{i + 1:02d}.txt": ls for i, ls in enumerate(sessions.values())}
        self._conv_id = conv.id

    def system(self, conv):
        listing = "\n".join(
            f"- {name} ({len(ls)} lines, {ls[0][: ls[0].find(']') + 1] if ls else ''})"
            for name, ls in self.files.items()
        )
        return (
            f"You answer questions about {subject(self.dataset)}. It is saved as text "
            f"files, one per session, one line per turn:\n{listing}\n\nUse the grep and "
            f"read_file tools to find what you need, then reply with the answer only. "
            f"{ANSWER_RULES}"
        )

    def run_tool(self, name, args):
        if name == "grep":
            pattern = str(args.get("pattern", ""))
            try:
                rx = re.compile(pattern, re.IGNORECASE)
            except re.error:
                rx = re.compile(re.escape(pattern), re.IGNORECASE)
            hits = [
                f"{f}:{i + 1}: {line[:400]}"
                for f, ls in self.files.items()
                for i, line in enumerate(ls)
                if rx.search(line)
            ]
            more = f"\n({len(hits) - 40} more matches)" if len(hits) > 40 else ""
            return "\n".join(hits[:40]) + more if hits else "no matches"
        if name == "read_file":
            ls = self.files.get(str(args.get("name", "")))
            if ls is None:
                return f"no such file; files are {', '.join(self.files)}"
            start = max(1, int(args.get("start") or 1))
            end = min(len(ls), int(args.get("end") or start + 79), start + 79)
            return "\n".join(f"{i}: {ls[i - 1][:2000]}" for i in range(start, end + 1))
        return f"unknown tool {name}"


class ZettelAgent(Agent):
    tools = [
        {
            "name": "memory_search",
            "description": "Search the memories of the conversation. Returns the most "
            "relevant turns, best first.",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string"},
                    "limit": {"type": "integer", "description": "default 10, at most 30"},
                },
                "required": ["query"],
            },
        }
    ]

    def __init__(self, llm, dataset, retriever: ZettelRetrieve, prefetch: bool = False):
        super().__init__(llm, dataset)
        self.retriever, self.prefetch = retriever, prefetch
        kind = "zettel-prefetch-agent" if prefetch else "zettel-agent"
        self.name = f"{kind}:{retriever.name.split(':')[1]}"

    def prepare(self, conv):
        self.retriever.prepare(conv)

    def system(self, conv):
        return (
            f"You answer questions about {subject(self.dataset)}. Its turns are stored "
            f"as memories; use the memory_search tool (as often as you need) to find "
            f"what you need, then reply with the answer only. {ANSWER_RULES}"
        )

    def first_message(self, conv, qi):
        if not self.prefetch:
            return question_block(conv, qi)
        # what a memory hook would inject before the agent starts
        found = self.retriever.search(conv.queries[qi][0], self.retriever.k)
        listing = "\n".join(f"- {' '.join(m.split())}" for m in found)
        return (
            f"Memories found for this question (search for more if they are not "
            f"enough):\n{listing}\n\n{question_block(conv, qi)}"
        )

    def run_tool(self, name, args):
        if name != "memory_search":
            return f"unknown tool {name}"
        limit = max(1, min(30, int(args.get("limit") or 10)))
        found = self.retriever.search(str(args.get("query", "")), limit)
        return "\n".join(f"- {' '.join(m.split())[:2000]}" for m in found) or "nothing found"


# ------------------------------------------------------------------
# run
# ------------------------------------------------------------------


def pick_questions(
    convs: list[Conversation], per_conv: int | None, sample: int | None, seed: int
) -> list[tuple[int, int]]:
    rng = random.Random(seed)
    if per_conv:
        out = []
        for ci, c in enumerate(convs):
            idx = list(range(len(c.queries)))
            out += [(ci, qi) for qi in sorted(rng.sample(idx, min(per_conv, len(idx))))]
        return out
    every = [(ci, qi) for ci, c in enumerate(convs) for qi in range(len(c.queries))]
    return sorted(rng.sample(every, sample)) if sample and sample < len(every) else every


def run(method: Method, convs, picks, judge_llm: LLM, verbose: bool = False) -> dict[str, Any]:
    rows = []
    t_start = time.perf_counter()
    for n, (ci, qi) in enumerate(picks):
        conv = convs[ci]
        method.prepare(conv)
        question, _evidence, cat = conv.queries[qi]
        gold = conv.answers[qi]
        try:
            response, replies = method.answer(conv, qi)
            error = None
        except urllib.error.HTTPError as exc:  # recorded as a wrong answer
            response, replies, error = "", [], f"HTTP {exc.code}"
        response = response.strip()
        correct = judge(judge_llm, question, gold, response)
        rows.append(
            {
                "conv": conv.id,
                "category": CATEGORY_NAMES.get(cat, str(cat)),
                "question": question,
                "gold": gold,
                "response": response,
                "correct": correct,
                "f1": round(token_f1(response, gold), 4),
                "llm_calls": len(replies),
                "context_tokens": sum(r.prompt_tokens for r in replies),
                "seconds": round(sum(r.seconds for r in replies), 3),
                "malformed_tool_calls": getattr(method, "malformed", 0),
                **({"error": error} if error else {}),
            }
        )
        if verbose or (n + 1) % 50 == 0:
            acc = statistics.fmean(r["correct"] for r in rows)
            print(
                f"  {method.name}: {n + 1}/{len(picks)} acc {acc:.3f} "
                f"({time.perf_counter() - t_start:.0f}s)",
                file=sys.stderr,
            )

    def summary(rs):
        return {
            "n": len(rs),
            "accuracy": round(statistics.fmean(r["correct"] for r in rs), 4),
            "f1": round(statistics.fmean(r["f1"] for r in rs), 4),
            "context_tokens": round(statistics.fmean(r["context_tokens"] for r in rs)),
            "llm_calls": round(statistics.fmean(r["llm_calls"] for r in rs), 2),
            "seconds": round(statistics.fmean(r["seconds"] for r in rs), 2),
            "malformed_tool_calls": sum(r["malformed_tool_calls"] for r in rs),
            "errors": sum(1 for r in rs if "error" in r),
        }

    cats: dict[str, list] = {}
    for r in rows:
        cats.setdefault(r["category"], []).append(r)
    return {
        "method": method.name,
        "overall": summary(rows),
        "by_category": {c: summary(rs) for c, rs in sorted(cats.items())},
        "rows": rows,
    }


def build_method(spec: str, llm: LLM, dataset: str, embed_factory, reranker_factory) -> Method:
    if spec == "full":
        if dataset == "longmemeval":
            raise SystemExit("full context is LoCoMo only (LongMemEval-S is ~115k tokens)")
        return FullContext(llm, dataset)
    if spec == "files":
        return FilesAgent(llm, dataset)
    kind, _, rest = spec.partition(":")
    if kind not in ("zettel", "zettel-agent", "zettel-prefetch-agent") or not rest:
        raise SystemExit(f"unknown method {spec!r}")
    config, _, k = rest.partition(":")
    cfg = builtin_configs().get(config) or parse_config(config)
    embed = embed_factory() if cfg.backend != "tfidf" else None
    reranker = reranker_factory() if cfg.rerank else None
    retriever = ZettelRetrieve(llm, dataset, config, int(k[1:]) if k else 10, embed, reranker)
    if kind == "zettel":
        return retriever
    return ZettelAgent(llm, dataset, retriever, prefetch=kind == "zettel-prefetch-agent")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--data", required=True)
    ap.add_argument("--method", action="append", default=[], help="repeatable; see above")
    ap.add_argument("--per-conv", type=int, default=None, help="questions per conversation")
    ap.add_argument("--sample", type=int, default=None, help="questions overall")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--llm-model", default="qwen4:35b-a3b")
    ap.add_argument("--judge-model", default=None, help="default: the reader model")
    ap.add_argument("--api", choices=["ollama", "openai"], default="ollama")
    ap.add_argument("--llm-url", default=None)
    ap.add_argument("--api-key-env", default=None)
    ap.add_argument("--num-ctx", type=int, default=65536, help="Ollama context window")
    ap.add_argument("--llm-cache", default="llm-cache.sqlite")
    ap.add_argument("--provider", default="ollama", help="embedding provider")
    ap.add_argument("--model", default=None, help="embedding model")
    ap.add_argument("--cache", default="embeddings-cache.sqlite", help="embedding cache")
    ap.add_argument("--reranker", default="cross-encoder")
    ap.add_argument("--json", default=None)
    ap.add_argument("--verbose", action="store_true")
    args = ap.parse_args(argv)

    convs = load_dataset(args.data)
    dataset = "longmemeval" if convs and convs[0].query_groups else "locomo"
    picks = pick_questions(convs, args.per_conv, args.sample, args.seed)
    llm_kw = dict(
        api=args.api,
        url=args.llm_url,
        api_key_env=args.api_key_env,
        cache=args.llm_cache,
        num_ctx=args.num_ctx,
    )
    llm = LLM(args.llm_model, **llm_kw)
    judge_llm = LLM(args.judge_model, **llm_kw) if args.judge_model else llm

    shared: dict[str, Any] = {}

    def embed_factory():
        if "embed" not in shared:
            from zettelkasten_memory.providers import get_provider

            kw = {"model": args.model} if args.model else {}
            shared["embed"] = CachedEmbed(
                get_provider(args.provider, **kw),
                args.cache,
                f"{args.provider}:{args.model or 'default'}",
            )
        return shared["embed"]

    def reranker_factory():
        if "reranker" not in shared:
            from zettelkasten_memory.rerank import get_reranker

            shared["reranker"] = get_reranker(args.reranker)
        return shared["reranker"]

    methods = [
        build_method(m, llm, dataset, embed_factory, reranker_factory)
        for m in (args.method or ["zettel:hybrid"])
    ]
    print(f"{dataset}: {len(picks)} questions, reader {args.llm_model}", file=sys.stderr)
    results = []
    head = f"{'method':30s} {'acc':>6s} {'F1':>6s} {'ctx tok':>8s} {'calls':>6s} {'s/q':>6s}"
    print(head + "\n" + "-" * len(head))
    for m in methods:
        r = run(m, convs, picks, judge_llm, args.verbose)
        results.append(r)
        o = r["overall"]
        print(
            f"{r['method']:30s} {o['accuracy']:6.3f} {o['f1']:6.3f} {o['context_tokens']:8d} "
            f"{o['llm_calls']:6.2f} {o['seconds']:6.2f}"
        )
        sys.stdout.flush()
        if args.json:  # write as we go: runs are long
            Path(args.json).write_text(
                json.dumps(
                    {
                        "dataset": dataset,
                        "reader": args.llm_model,
                        "judge": args.judge_model or args.llm_model,
                        "questions": len(picks),
                        "seed": args.seed,
                        "results": results,
                    },
                    indent=2,
                )
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
