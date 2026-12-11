"""The local-model loop: a rejected final submit gets retries instead of erasing the answer."""

import json
from types import SimpleNamespace as NS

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
