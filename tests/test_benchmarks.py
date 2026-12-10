"""The benchmark harnesses: loaders, scoring and the QA loop, on tiny
synthetic data with a scripted LLM (no models, no downloads)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "benchmarks"))

import qa  # noqa: E402
import retrieval  # noqa: E402


def _longmemeval_file(tmp_path: Path) -> Path:
    def session(*turns):
        return [
            {"role": r, "content": c, **({"has_answer": True} if h else {})} for r, c, h in turns
        ]

    items = [
        {
            "question_id": "q1",
            "question_type": "single-session-user",
            "question": "What degree did I graduate with?",
            "question_date": "2023/05/30 (Tue) 23:40",
            "answer": "Business Administration",
            "answer_session_ids": ["s2"],
            "haystack_session_ids": ["s1", "s2", "s3"],
            "haystack_dates": ["2023/05/01 (Mon) 10:00", "2023/05/02 (Tue) 10:00", "2023/05/03"],
            "haystack_sessions": [
                session(
                    ("user", "How do I bake sourdough bread?", False),
                    ("assistant", "Start with a levain.", False),
                ),
                session(
                    ("user", "I graduated with a degree in Business Administration.", True),
                    ("assistant", "Congratulations on the degree!", False),
                ),
                session(("user", "Recommend a hiking trail near Denver.", False)),
            ],
        },
        {
            "question_id": "q2_abs",
            "question_type": "single-session-user",
            "question": "What is my cat called?",
            "question_date": "2023/05/30",
            "answer": "never mentioned",
            "answer_session_ids": [],
            "haystack_session_ids": ["s1"],
            "haystack_dates": ["2023/05/01"],
            "haystack_sessions": [session(("user", "hello", False))],
        },
    ]
    p = tmp_path / "lme.json"
    p.write_text(json.dumps(items))
    return p


def test_longmemeval_loader_and_session_recall(tmp_path):
    convs = retrieval.load_dataset(_longmemeval_file(tmp_path))
    assert [c.id for c in convs] == ["q1"]  # abstention skipped
    c = convs[0]
    assert c.queries[0][1] == ["s2:0"] and c.query_groups == [["s2"]]
    assert c.memories[2][1].startswith("[2023/05/02 (Tue) 10:00] user: I graduated")
    assert c.answers == ["Business Administration"] and c.query_dates[0].startswith("2023/05/30")
    r = retrieval.evaluate(convs, retrieval.Config("tfidf", "tfidf"), None)
    assert r["overall"]["recall@5"] == 1.0
    assert r["overall"]["session_recall@1"] == 1.0
    assert set(r["by_category"]) == {"single-session-user"}


def test_token_f1_and_judge_parsing():
    assert qa.token_f1("The 7 May 2023", "7 May 2023") == 1.0
    assert qa.token_f1("Paris", "London") == 0.0
    assert 0 < qa.token_f1("psychology and counseling", "Psychology, counseling certification") < 1

    class Fixed:
        def __init__(self, text):
            self.text = text

        def chat(self, *a, **k):
            return qa.Reply(self.text, [], 1, 1, 0.0)

    assert qa.judge(Fixed("CORRECT"), "q", "a", "a") is True
    assert qa.judge(Fixed("Incorrect"), "q", "a", "b") is False
    assert qa.judge(Fixed("WRONG"), "q", "a", "b") is False


class ScriptedLLM:
    """Plays an agent: greps for 'degree', then answers from the hit. Answers
    single-shot prompts from whatever the prompt contains; the judge says
    CORRECT when the gold words appear in the response."""

    api = "ollama"

    def __init__(self):
        self.seen: list[list[dict]] = []

    def chat(self, messages, tools=None, max_tokens=200):
        self.seen.append(messages)
        system = messages[0]["content"]
        if system.startswith("You grade"):
            u = messages[1]["content"]
            gold = u.split("Gold answer: ")[1].split("\n")[0]
            resp = u.split("Response: ")[1]
            return qa.Reply("CORRECT" if gold.lower() in resp.lower() else "WRONG", [], 50, 1, 0.0)
        if tools and not any(m["role"] == "tool" for m in messages):
            name = tools[0]["name"]
            args = {"pattern": "degree"} if name == "grep" else {"query": "degree graduated"}
            return qa.Reply("", [{"id": "c0", "name": name, "arguments": args}], 100, 5, 0.0)
        text = " ".join(str(m.get("content", "")) for m in messages)
        answer = "Business Administration" if "Business Administration" in text else "unknown"
        return qa.Reply(answer, [], 200, 3, 0.0)

    assistant_message = qa.LLM.assistant_message
    tool_message = qa.LLM.tool_message


@pytest.mark.parametrize(
    "spec", ["files", "zettel:tfidf:k2", "zettel-agent:tfidf", "zettel-prefetch-agent:tfidf:k2"]
)
def test_qa_methods_answer_and_are_graded(tmp_path, spec):
    convs = retrieval.load_dataset(_longmemeval_file(tmp_path))
    llm = ScriptedLLM()
    method = qa.build_method(spec, llm, "longmemeval", lambda: None, lambda: None)
    r = qa.run(method, convs, [(0, 0)], llm)
    row = r["rows"][0]
    assert row["correct"] and row["response"] == "Business Administration", row
    assert r["overall"]["accuracy"] == 1.0
    if spec == "zettel-prefetch-agent:tfidf:k2":  # the answer is already in the prompt
        assert "Memories found" in llm.seen[0][1]["content"]
    elif spec != "zettel:tfidf:k2":  # agents: one tool round, then the answer
        assert row["llm_calls"] == 2
        tool_out = [m for m in llm.seen[1] if m["role"] == "tool"][0]["content"]
        assert "Business Administration" in tool_out


def test_files_agent_tools(tmp_path):
    convs = retrieval.load_dataset(_longmemeval_file(tmp_path))
    agent = qa.FilesAgent(ScriptedLLM(), "longmemeval")
    agent.prepare(convs[0])
    assert list(agent.files) == ["session_01.txt", "session_02.txt", "session_03.txt"]
    assert agent.run_tool("grep", {"pattern": "DEGREE"}).startswith("session_02.txt:1:")
    # an invalid regex is searched as literal text
    assert agent.run_tool("grep", {"pattern": "(Tue"}).startswith("session_02")
    assert agent.run_tool("read_file", {"name": "session_01.txt", "start": 2}).startswith("2: [")
    assert "no such file" in agent.run_tool("read_file", {"name": "x"})
    assert "session_02.txt (2 lines, [2023/05/02 (Tue) 10:00])" in agent.system(convs[0])


def test_full_context_refuses_longmemeval():
    with pytest.raises(SystemExit):
        qa.build_method("full", ScriptedLLM(), "longmemeval", None, None)


def test_question_sampling_is_stable():
    convs = [retrieval.Conversation(str(i), [], [("q", ["k"], 1)] * 30) for i in range(3)]
    a = qa.pick_questions(convs, 5, None, seed=0)
    assert a == qa.pick_questions(convs, 5, None, seed=0) and len(a) == 15
    assert len(qa.pick_questions(convs, None, 7, seed=0)) == 7


def test_agent_recovers_from_a_malformed_tool_call(tmp_path):
    """Ollama answers 500 when it cannot parse a tool call: the agent tells
    the model and goes on; the step is counted."""
    import urllib.error

    convs = retrieval.load_dataset(_longmemeval_file(tmp_path))

    class OnceBroken(ScriptedLLM):
        failed = False

        def chat(self, messages, tools=None, max_tokens=200):
            if tools and not self.failed:
                self.failed = True
                raise urllib.error.HTTPError("u", 500, "parse", {}, None)
            return super().chat(messages, tools, max_tokens)

    llm = OnceBroken()
    method = qa.build_method("files", llm, "longmemeval", None, None)
    r = qa.run(method, convs, [(0, 0)], llm)
    row = r["rows"][0]
    assert row["correct"] and row["malformed_tool_calls"] == 1
    assert r["overall"]["malformed_tool_calls"] == 1 and r["overall"]["errors"] == 0
    assert any("could not be parsed" in str(m.get("content")) for m in llm.seen[1])
