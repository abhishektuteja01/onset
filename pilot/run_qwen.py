"""Run the base Qwen3-4B (vLLM on Explorer, reached through an SSH tunnel) over both views (pilot).

Uses RCAEval's reference tool loop, swapped onto the on-call toolkit, tools and prompt.

ssh -N -L 8000:<node>:8000 explorer &
python pilot/run_qwen.py --modes oracle oncall
"""

import argparse
import functools
import json
import sys
from pathlib import Path

import litellm
from RCAEval.agent import react

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "pilot"))
import oncall  # noqa: E402

react.CaseToolkit = oncall.OnCallToolkit
react.TOOL_SPECS = [{"type": "function", "function": t} for t in oncall.TOOLS]
react.system_prompt = lambda version=None: oncall.SYSTEM
react.case_prompt = oncall.case_prompt

MODEL = "openai/Qwen/Qwen3-4B-Instruct-2507"


def main(a):
    completion = functools.partial(litellm.completion, api_base=a.api_base, api_key="local")
    for mode in a.modes:
        out = ROOT / "runs" / f"{mode}-qwen4b"
        for case in sorted((ROOT / "views" / f"{mode}-re2-ob" / "cases").iterdir()):
            rec = out / case.name
            if (rec / "prediction.json").exists():
                continue
            rec.mkdir(parents=True, exist_ok=True)
            try:
                pred, records = react.run_case(str(case), MODEL, max_steps=a.max_steps, completion=completion,
                                               cost=lambda r: 0.0)
                stop = pred["stop_reason"]
            except Exception as e:  # context overflow or a server error ends the case as a miss
                pred, records, stop = {"ranks": [], "usage": {}}, [], f"error: {type(e).__name__}: {str(e)[:200]}"
            calls = [r for r in records if r.get("type") == "tool_call"]
            p = {"case_id": case.name, "mode": mode, "model": "qwen4b", "ranks": pred["ranks"], "stop": stop,
                 "tool_calls": len(calls), "pivot_moves": sum(1 for c in calls if "pivot" in (c.get("args") or {})),
                 "usage": pred.get("usage", {})}
            (rec / "trajectory.jsonl").write_text("".join(json.dumps(r, default=str) + "\n" for r in records))
            (rec / "prediction.json").write_text(json.dumps(p, indent=1))
            print(f"{mode:6} qwen4b {case.name} {stop:9} calls={p['tool_calls']:2} top={p['ranks'][:1]}", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--modes", nargs="+", default=["oracle", "oncall"])
    ap.add_argument("--api-base", default="http://localhost:8000/v1")
    ap.add_argument("--max-steps", type=int, default=20)
    main(ap.parse_args())
