"""Run a local model (vLLM, OpenAI-compatible) through onset's tool loop (agents/loop.py) on the
on-call toolkit, tools and prompt. Models and their settings live in [local].

On the laptop, through a tunnel: ssh -f -N -L 8000:<node>:8000 explorer
On a GPU node: cluster/run_local.sbatch serves the model and runs this loop next to it.
"""

import functools
import json
from concurrent.futures import ProcessPoolExecutor

import litellm

from onset.agents import loop
from onset.agents.claude import write_json
from onset.tools import toolkit
from onset.tools.mcp_server import record_call

TOOL_SPECS = [{"type": "function", "function": t} for t in toolkit.TOOLS]


def model_cfg(local, name):
    """The [[local.models]] entry for a name; "<name>-think" is the same model with thinking on."""
    base, think = (name[:-6], True) if name.endswith("-think") else (name, False)
    m = next((m for m in local["models"] if m["name"] == base), None)
    if m is None:
        raise SystemExit(f"no [[local.models]] entry named {base!r}")
    if think and not m.get("reasoning_parser"):
        raise SystemExit(f"{base} cannot think (no reasoning_parser)")
    return m, think


def served(m):
    """The model name requests carry: the adapter's name for a LoRA entry (vLLM serves the base under its hf name)."""
    return m["name"] if m.get("lora") else m["hf"]


def completion_fn(local, m, think):
    """litellm.completion bound to the server, the model card's sampling and the thinking switch."""
    s = dict(m["think_sampling"] if think else m["sampling"])
    s.pop("temperature")  # the loop passes temperature itself
    extra = {"chat_template_kwargs": {"enable_thinking": think}}
    if "top_k" in s:
        extra["top_k"] = s.pop("top_k")
    if "reasoning_effort" in m:  # gpt-oss: always reasons, the effort is its only switch
        extra["reasoning_effort"] = m["reasoning_effort"]
    return functools.partial(litellm.completion, api_base=local["api_base"], api_key="local", extra_body=extra, **s)


def temperature(m, think):
    return (m["think_sampling"] if think else m["sampling"])["temperature"]


def check(local, name):
    """(ok, detail): can the server answer one request with a tool call? Run before a batch."""
    m, think = model_cfg(local, name)
    tool = {"type": "function", "function": {"name": "get_metric", "description": "Get one metric",
            "parameters": {"type": "object", "properties": {"name": {"type": "string"}}, "required": ["name"]}}}
    try:
        r = completion_fn(local, m, think)(model=f"openai/{served(m)}", tools=[tool], timeout=120,
                                           temperature=temperature(m, think),
                                           messages=[{"role": "user", "content": "What is the CPU of cartservice? Use the tool."}])
    except Exception as e:
        return False, f"no answer from {local['api_base']} ({type(e).__name__}: {str(e)[:200]}). Is the server up?"
    if r.model.removeprefix("openai/") != served(m):
        return False, f"answered by {r.model}, not {served(m)}"
    calls = r.choices[0].message.tool_calls or []
    if not calls:
        return False, f"server answered but made no tool call: {r.choices[0].message.content!r:.200}"
    try:  # the loop forces submit by name at the step limit and on context overflow
        f = completion_fn(local, m, think)(model=f"openai/{served(m)}", tools=[tool], timeout=120,
                                           temperature=temperature(m, think),
                                           tool_choice={"type": "function", "function": {"name": "get_metric"}},
                                           messages=[{"role": "user", "content": "What is the CPU of cartservice?"}])
        forced = f.choices[0].message.tool_calls or []
    except Exception as e:
        return False, f"server cannot force a named tool call (the loop forces submit): {type(e).__name__}: {str(e)[:200]}"
    if not forced:
        return False, "server cannot force a named tool call (the loop forces submit): forced request made no tool call"
    return True, (f"{m['hf']} called {calls[0].function.name}({calls[0].function.arguments}); "
                  f"forced call: {forced[0].function.name}({forced[0].function.arguments})")


def recording_toolkit(rec):
    """OnCallToolkit that saves calls.jsonl, results.jsonl and submission.json, like the MCP server does."""
    class Recording(toolkit.OnCallToolkit):
        def call(self, name, args=None):
            result = super().call(name, args)
            record_call(rec, self, result, name)
            return result
    return Recording


def run_case(mode, case_dir, rec, local, name, wrap=None):
    """Investigate one case into folder rec; returns the prediction, or None if it already ran (resume).

    wrap(completion, toolkit class) -> the same two, traced (the app only); eval runs pass nothing.
    """
    if (rec / "prediction.json").exists():
        return None
    m, think = model_cfg(local, name)
    rec.mkdir(parents=True, exist_ok=True)
    for f in ("calls.jsonl", "results.jsonl", "submission.json", "failed.json"):  # a rerun starts clean
        (rec / f).unlink(missing_ok=True)
    completion, kit = completion_fn(local, m, think), recording_toolkit(rec)
    if wrap:
        completion, kit = wrap(completion, kit)
    try:
        pred, records = loop.run_case(str(case_dir), f"openai/{served(m)}", kit, TOOL_SPECS,
                                      completion, local["max_steps"], temperature(m, think),
                                      local["submit_retries"])
    except Exception as e:  # a server error (the loop handles context overflow): failed.json, so resume retries it
        p = {"case_id": case_dir.name, "mode": mode, "model": name, "ranks": [], "tool_calls": 0, "usage": {},
             "stop": f"error: {type(e).__name__}: {str(e)[:200]}", "failed": True}
        write_json(rec / "failed.json", p)
        return p
    calls = [r for r in records if r.get("type") == "tool_call"]
    p = {"case_id": case_dir.name, "mode": mode, "model": name, "ranks": pred["ranks"], "stop": pred["stop_reason"],
         "tool_calls": len(calls), "pivot_moves": sum(1 for c in calls if "pivot" in (c.get("args") or {})),
         "usage": pred.get("usage", {}), "dropped_seqs": pred["dropped_seqs"]}
    (rec / "trajectory.jsonl").write_text("".join(json.dumps(r, default=str) + "\n" for r in records))
    write_json(rec / "prediction.json", p)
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
