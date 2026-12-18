"""The local-model loop: a rejected final submit gets retries, and a context overflow still ends in an answer."""

import copy
import json
from types import SimpleNamespace as NS

import litellm

from onset.agents.loop import run_case


class FakeToolkit:
    """Accepts a submit only when every name is a known candidate, like OnCallToolkit."""
    CANDIDATES = {"orders-db_mem", "carts_cpu"}

    def __init__(self, case_dir):
        self.task = {"case_id": "c1", "mode": "oracle", "system": "S", "pivot_time": 0, "data_start": 0, "data_end": 1}
        self.calls, self.submission = [], None

    def call(self, name, args):
        bad = [r for r in args.get("ranks", []) if r not in self.CANDIDATES] if name == "submit" else []
        ok = not bad
        if name == "submit" and ok:
            self.submission = {"ranks": args["ranks"], "reasoning": None}
        self.calls.append({"seq": len(self.calls) + 1, "tool": name, "args": args, "ok": ok, "error": None})
        return {"accepted": True} if ok else {"error": f"not in candidates: {bad}"}


def scripted(*turns):
    """A fake model that makes one tool call per turn, in order."""
    turns = iter(turns)

    def completion(**kwargs):
        name, args = next(turns)
        tc = NS(id="t", function=NS(name=name, arguments=json.dumps(args)))
        return NS(usage=None, choices=[NS(message=NS(content="", tool_calls=[tc]))])
    return completion


def test_rejected_final_submit_gets_retries():
    typo, good = ("submit", {"ranks": ["orders_db_mem"]}), ("submit", {"ranks": ["orders-db_mem"]})
    look = ("get_metric", {"name": "carts_cpu"})

    def run(retries):
        pred, _ = run_case("x", "m", FakeToolkit, [], scripted(look, typo, good), max_steps=1,
                           temperature=0, submit_retries=retries)
        return pred

    fixed = run(2)
    assert (fixed["stop_reason"], fixed["ranks"], fixed["usage"]["submit_retries"]) == ("submit", ["orders-db_mem"], 1)
    assert run(0)["stop_reason"] == "no_submit"


LIMIT = 50_000  # chars the fake server accepts


def overflow():
    return litellm.ContextWindowExceededError("too long", "m", "openai")


def sized(*turns):
    """A fake server: overflows when the history passes LIMIT chars, else plays the next (content, tool, args)."""
    turns, sent = iter(turns), []

    def completion(**kwargs):
        sent.append(copy.deepcopy(kwargs))
        if sum(len(m.get("content") or "") for m in kwargs["messages"]) > LIMIT:
            raise overflow()
        content, name, args = next(turns)
        tc = NS(id=f"t{len(sent)}", function=NS(name=name, arguments=json.dumps(args)))
        return NS(usage=None, choices=[NS(message=NS(content=content, tool_calls=[tc]))])
    return completion, sent


def test_context_overflow_forces_submit():
    runaway = ("x" * (2 * LIMIT), "get_metric", {"name": "carts_cpu"})
    completion, sent = sized(runaway, ("", "submit", {"ranks": ["orders-db_mem"]}))
    pred, records = run_case("x", "m", FakeToolkit, [], completion, max_steps=20, temperature=0, submit_retries=1)
    last = sent[-1]
    assert (pred["stop_reason"], pred["ranks"], pred["dropped_seqs"]) == ("submit_context_full", ["orders-db_mem"], [1])
    assert last["tool_choice"]["function"]["name"] == "submit"
    msgs = last["messages"]
    assistant = next(m for m in msgs if m["role"] == "assistant")
    assert len(assistant["content"]) < 100
    assert [tc["id"] for tc in assistant["tool_calls"]] == [m["tool_call_id"] for m in msgs if m["role"] == "tool"]
    assert "context full" in next(m for m in msgs if m["role"] == "tool")["content"]
    assert sum(m["content"].startswith("Limit reached") for m in msgs if m["role"] == "user") == 1
    assert any(r["type"] == "context_full" for r in records)


def test_second_overflow_stops_cleanly():
    calls = []

    def completion(**kwargs):
        calls.append(1)
        if len(calls) > 1:
            raise overflow()
        tc = NS(id="t1", function=NS(name="get_metric", arguments=json.dumps({"name": "carts_cpu"})))
        return NS(usage=None, choices=[NS(message=NS(content="", tool_calls=[tc]))])

    pred, records = run_case("x", "m", FakeToolkit, [], completion, max_steps=20, temperature=0, submit_retries=2)
    assert (pred["stop_reason"], pred["ranks"], len(calls)) == ("context_overflow", [], 3)
    assert [r["type"] for r in records if r["type"] in ("message", "tool_call")] == ["message", "tool_call"]


def test_loop_passes_reasoning_back():
    sent, turns = [], iter([("R1", "get_metric", {"name": "carts_cpu"}), ("", "submit", {"ranks": ["carts_cpu"]})])

    def completion(**kwargs):
        sent.append(copy.deepcopy(kwargs))
        reasoning, name, args = next(turns)
        tc = NS(id=f"t{len(sent)}", function=NS(name=name, arguments=json.dumps(args)))
        return NS(usage=None, choices=[NS(message=NS(content="", reasoning_content=reasoning, tool_calls=[tc]))])

    pred, records = run_case("x", "m", FakeToolkit, [], completion, max_steps=20, temperature=0, submit_retries=0)
    assert pred["stop_reason"] == "submit"
    assert [m["reasoning"] for m in sent[1]["messages"] if m["role"] == "assistant"] == ["R1"]
    assert "reasoning" not in [r for r in records if r["type"] == "message"][1]  # empty reasoning adds no key
