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

react.CaseToolkit = toolkit.OnCallToolkit
react.TOOL_SPECS = [{"type": "function", "function": t} for t in toolkit.TOOLS]
react.system_prompt = lambda version=None: prompts.SYSTEM
react.case_prompt = prompts.case_prompt


def completion_fn(q):
    return functools.partial(litellm.completion, api_base=q["api_base"], api_key="local")


def run_case(mode, case_dir, out_dir, q):
    """Investigate one case; returns the prediction, or None if it already ran."""
    rec = out_dir / case_dir.name
    if (rec / "prediction.json").exists():
        return None
    rec.mkdir(parents=True, exist_ok=True)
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
