"""Run Qwen3-4B (vLLM on Explorer, through an SSH tunnel) with RCAEval's reference tool loop,
swapped onto the on-call toolkit, tools and prompt.

ssh -f -N -L 8000:<node>:8000 explorer
"""

import functools
import json

import litellm
from RCAEval.agent import react

from onset.agents import prompts
from onset.tools import toolkit
from onset.tools.mcp_server import record_call

react.CaseToolkit = toolkit.OnCallToolkit
react.TOOL_SPECS = [{"type": "function", "function": t} for t in toolkit.TOOLS]
react.system_prompt = lambda version=None: prompts.SYSTEM
react.case_prompt = prompts.case_prompt


def completion_fn(q):
    return functools.partial(litellm.completion, api_base=q["api_base"], api_key="local")


def check(q):
    """(ok, detail): can the server answer one request with a tool call? Run before a batch."""
    tool = {"type": "function", "function": {"name": "get_metric", "description": "Get one metric",
            "parameters": {"type": "object", "properties": {"name": {"type": "string"}}, "required": ["name"]}}}
    try:
        r = completion_fn(q)(model=q["model"], tools=[tool], timeout=60,
                             messages=[{"role": "user", "content": "What is the CPU of cartservice? Use the tool."}])
    except Exception as e:
        return False, f"no answer from {q['api_base']} ({type(e).__name__}: {str(e)[:200]}). Is the SSH tunnel up?"
    calls = r.choices[0].message.tool_calls or []
    if not calls:
        return False, f"server answered but made no tool call: {r.choices[0].message.content!r:.200}"
    return True, f"{q['model']} called {calls[0].function.name}({calls[0].function.arguments})"


def recording_toolkit(rec):
    """OnCallToolkit that saves calls.jsonl, results.jsonl and submission.json, like the MCP server does."""
    class Recording(toolkit.OnCallToolkit):
        def call(self, name, args=None):
            result = super().call(name, args)
            record_call(rec, self, result, name)
            return result
    return Recording


def run_case(mode, case_dir, out_dir, q):
    """Investigate one case; returns the prediction, or None if it already ran."""
    rec = out_dir / case_dir.name
    if (rec / "prediction.json").exists():
        return None
    rec.mkdir(parents=True, exist_ok=True)
    for f in ("calls.jsonl", "results.jsonl", "submission.json"):  # a rerun starts clean
        (rec / f).unlink(missing_ok=True)
    react.CaseToolkit = recording_toolkit(rec)
    try:
        pred, records = react.run_case(str(case_dir), q["model"], max_steps=q["max_steps"],
                                       completion=completion_fn(q), cost=lambda r: 0.0)
        stop = pred["stop_reason"]
    except Exception as e:  # context overflow or a server error ends the case as a miss
        pred, records, stop = {"ranks": [], "usage": {}}, [], f"error: {type(e).__name__}: {str(e)[:200]}"
    calls = [r for r in records if r.get("type") == "tool_call"]
    p = {"case_id": case_dir.name, "mode": mode, "model": q["name"], "ranks": pred["ranks"], "stop": stop,
         "tool_calls": len(calls), "pivot_moves": sum(1 for c in calls if "pivot" in (c.get("args") or {})),
         "usage": pred.get("usage", {})}
    (rec / "trajectory.jsonl").write_text("".join(json.dumps(r, default=str) + "\n" for r in records))
    (rec / "prediction.json").write_text(json.dumps(p, indent=1))
    return p
