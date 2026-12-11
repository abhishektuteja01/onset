"""Run a local model (vLLM, OpenAI-compatible) with RCAEval's reference tool loop,
swapped onto the on-call toolkit, tools and prompt. Models and their settings live in [local].

On the laptop, through a tunnel: ssh -f -N -L 8000:<node>:8000 explorer
On a GPU node: cluster/run_local.sbatch serves the model and runs this loop next to it.
"""

import functools
import json
from concurrent.futures import ProcessPoolExecutor

import litellm
from RCAEval.agent import react

from onset.agents import prompts
from onset.tools import toolkit
from onset.tools.mcp_server import record_call

react.CaseToolkit = toolkit.OnCallToolkit
react.TOOL_SPECS = [{"type": "function", "function": t} for t in toolkit.TOOLS]
react.system_prompt = lambda version=None: prompts.SYSTEM
react.case_prompt = prompts.case_prompt


def model_cfg(local, name):
    """The [[local.models]] entry for a name; "<name>-think" is the same model with thinking on."""
    base, think = (name[:-6], True) if name.endswith("-think") else (name, False)
    m = next((m for m in local["models"] if m["name"] == base), None)
    if m is None:
        raise SystemExit(f"no [[local.models]] entry named {base!r}")
    if think and not m.get("reasoning_parser"):
        raise SystemExit(f"{base} cannot think (no reasoning_parser)")
    return m, think


def completion_fn(local, m, think):
    """litellm.completion bound to the server, the model card's sampling and the thinking switch."""
    s = dict(m["think_sampling"] if think else m["sampling"])
    s.pop("temperature")  # react passes temperature itself
    extra = {"chat_template_kwargs": {"enable_thinking": think}}
    if "top_k" in s:
        extra["top_k"] = s.pop("top_k")
    return functools.partial(litellm.completion, api_base=local["api_base"], api_key="local", extra_body=extra, **s)


def temperature(m, think):
    return (m["think_sampling"] if think else m["sampling"])["temperature"]


def check(local, name):
    """(ok, detail): can the server answer one request with a tool call? Run before a batch."""
    m, think = model_cfg(local, name)
    tool = {"type": "function", "function": {"name": "get_metric", "description": "Get one metric",
            "parameters": {"type": "object", "properties": {"name": {"type": "string"}}, "required": ["name"]}}}
    try:
        r = completion_fn(local, m, think)(model=f"openai/{m['hf']}", tools=[tool], timeout=120,
                                           temperature=temperature(m, think),
                                           messages=[{"role": "user", "content": "What is the CPU of cartservice? Use the tool."}])
    except Exception as e:
        return False, f"no answer from {local['api_base']} ({type(e).__name__}: {str(e)[:200]}). Is the server up?"
    calls = r.choices[0].message.tool_calls or []
    if not calls:
        return False, f"server answered but made no tool call: {r.choices[0].message.content!r:.200}"
    return True, f"{m['hf']} called {calls[0].function.name}({calls[0].function.arguments})"


def recording_toolkit(rec):
    """OnCallToolkit that saves calls.jsonl, results.jsonl and submission.json, like the MCP server does."""
    class Recording(toolkit.OnCallToolkit):
        def call(self, name, args=None):
            result = super().call(name, args)
            record_call(rec, self, result, name)
            return result
    return Recording


def run_case(mode, case_dir, rec, local, name):
    """Investigate one case into folder rec; returns the prediction, or None if it already ran (resume).

    Runs in its own process: react.CaseToolkit is module-global, so threads would share it.
    """
    if (rec / "prediction.json").exists():
        return None
    m, think = model_cfg(local, name)
    rec.mkdir(parents=True, exist_ok=True)
    for f in ("calls.jsonl", "results.jsonl", "submission.json"):  # a rerun starts clean
        (rec / f).unlink(missing_ok=True)
    react.CaseToolkit = recording_toolkit(rec)
    try:
        pred, records = react.run_case(str(case_dir), f"openai/{m['hf']}", max_steps=local["max_steps"],
                                       temperature=temperature(m, think), completion=completion_fn(local, m, think),
                                       cost=lambda r: 0.0)
        stop = pred["stop_reason"]
    except Exception as e:  # context overflow or a server error ends the case as a miss
        pred, records, stop = {"ranks": [], "usage": {}}, [], f"error: {type(e).__name__}: {str(e)[:200]}"
    calls = [r for r in records if r.get("type") == "tool_call"]
    p = {"case_id": case_dir.name, "mode": mode, "model": name, "ranks": pred["ranks"], "stop": stop,
         "tool_calls": len(calls), "pivot_moves": sum(1 for c in calls if "pivot" in (c.get("args") or {})),
         "usage": pred.get("usage", {})}
    (rec / "trajectory.jsonl").write_text("".join(json.dumps(r, default=str) + "\n" for r in records))
    (rec / "prediction.json").write_text(json.dumps(p, indent=1))
    return p


def run_all(jobs, local, workers):
    """jobs: [(mode, case_dir, rec, name)]. Yields predictions as they finish (skipped ones are not yielded)."""
    with ProcessPoolExecutor(workers) as ex:
        for p in ex.map(_run, [(j, local) for j in jobs]):
            if p:
                yield p


def _run(arg):
    (mode, case_dir, rec, name), local = arg
    return run_case(mode, case_dir, rec, local, name)
