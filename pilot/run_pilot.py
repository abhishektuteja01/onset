"""Run Claude Code (claude -p) and BARO over the oracle and on-call views, then score them (pilot).

Each case is its own `claude -p` process: an empty temp dir, no user settings or
CLAUDE.md (--setting-sources ""), no built-in tools (--tools ""), and only this
case's MCP server. Auth is the logged-in Claude subscription.

python pilot/run_pilot.py run   --models haiku sonnet opus --modes oracle oncall --workers 3
python pilot/run_pilot.py score
"""

import argparse
import json
import shutil
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "pilot"))
from oncall import OnCallToolkit, full_prompt  # noqa: E402

VIEWS, RUNS, DATASET = ROOT / "views", ROOT / "runs", "re2-ob"


def claude_cmd(prompt, model, mcp_config):
    return ["claude", "-p", prompt, "--model", model, "--setting-sources", "", "--tools", "",
            "--mcp-config", str(mcp_config), "--strict-mcp-config", "--allowedTools", "mcp__rcaeval",
            "--output-format", "json", "--no-session-persistence", "--disable-slash-commands"]


def run_case(mode, model, case_dir, out_dir, timeout=900):
    rec = out_dir / case_dir.name
    if (rec / "prediction.json").exists():
        return json.loads((rec / "prediction.json").read_text())
    shutil.rmtree(rec, ignore_errors=True)
    rec.mkdir(parents=True)
    task = json.loads((case_dir / "task.json").read_text())
    work = Path(tempfile.mkdtemp(prefix="oncall-"))
    cfg = work / "mcp.json"
    cfg.write_text(json.dumps({"mcpServers": {"rcaeval": {
        "command": str(ROOT / ".venv/bin/python"),
        "args": [str(ROOT / "pilot/oncall_mcp.py"), "--case", str(case_dir), "--record", str(rec)]}}}))
    started, stop = time.time(), None
    try:
        p = subprocess.run(claude_cmd(full_prompt(task), model, cfg), cwd=work, capture_output=True, text=True, timeout=timeout)
        stdout, stop = p.stdout, (None if p.returncode == 0 else f"exit_{p.returncode}")
        (rec / "stderr.txt").write_text(p.stderr[-20000:])
    except subprocess.TimeoutExpired as e:
        stdout, stop = (e.stdout or b"").decode() if isinstance(e.stdout, bytes) else (e.stdout or ""), "timeout"
    shutil.rmtree(work, ignore_errors=True)
    (rec / "stdout.json").write_text(stdout)
    usage = {"wall_time_s": round(time.time() - started, 1)}
    try:
        out = json.loads(stdout)
        u = out.get("usage") or {}
        usage.update(cost_usd=out.get("total_cost_usd"), turns=out.get("num_turns"),
                     input_tokens=sum(int(u.get(k) or 0) for k in ("input_tokens", "cache_creation_input_tokens", "cache_read_input_tokens")),
                     output_tokens=int(u.get("output_tokens") or 0))
    except (json.JSONDecodeError, TypeError):
        pass
    calls = [json.loads(l) for l in open(rec / "calls.jsonl")] if (rec / "calls.jsonl").exists() else []
    sub = json.loads((rec / "submission.json").read_text()) if (rec / "submission.json").exists() else {"ranks": []}
    pred = {"case_id": case_dir.name, "mode": mode, "model": model, "ranks": sub.get("ranks", []),
            "reasoning": sub.get("reasoning"), "stop": stop or ("submit" if sub.get("ranks") else "no_submit"),
            "tool_calls": len(calls), "pivot_moves": sum(1 for c in calls if "pivot" in c.get("args", {})), "usage": usage}
    (rec / "prediction.json").write_text(json.dumps(pred, indent=1))
    return pred


def run_baro(mode, case_dir):
    tk = OnCallToolkit(str(case_dir))
    r = tk.call("rank_anomalies", {"modality": "metrics", "top_k": 10})
    return {"case_id": case_dir.name, "mode": mode, "model": "baro", "ranks": [x["name"] for x in r.get("ranked", [])],
            "stop": "submit" if "ranked" in r else r.get("error"), "usage": {}}


def cmd_run(a):
    jobs = []
    for mode in a.modes:
        view = VIEWS / f"{mode}-{DATASET}" / "cases"
        cases = sorted(view.iterdir())
        out = RUNS / f"{mode}-baro"
        out.mkdir(parents=True, exist_ok=True)
        with open(out / "preds.jsonl", "w") as f:
            for c in cases:
                f.write(json.dumps(run_baro(mode, c)) + "\n")
        for model in a.models:
            for c in cases:
                jobs.append((mode, model, c, RUNS / f"{mode}-{model}"))
    order = {m: i for i, m in enumerate(a.models)}
    jobs.sort(key=lambda j: (order[j[1]], j[2].name, j[0]))  # each case's two modes run back to back
    print(f"{len(jobs)} claude runs", flush=True)

    def go(j):
        p = run_case(*j)
        print(f"{p['mode']:6} {p['model']:6} {p['case_id']} {p['stop']:9} calls={p['tool_calls']:2} "
              f"top={p['ranks'][:1]} ${p['usage'].get('cost_usd') or 0:.3f} {p['usage'].get('wall_time_s')}s", flush=True)
        return p

    with ThreadPoolExecutor(a.workers) as ex:
        list(ex.map(go, jobs))


def service_of(entry, services):
    entry = entry.strip().lower()
    hits = [s for s in services if entry == s or entry.startswith(s + "_")]
    return max(hits, key=len) if hits else None


def cmd_score(a):
    answers = {json.loads(l)["case_id"]: json.loads(l) for l in open(ROOT / "agent_tasks" / f"{DATASET}.answers.jsonl")}
    rows = []
    for d in sorted(RUNS.iterdir()):
        mode, model = d.name.split("-", 1)
        preds = ([json.loads(l) for l in open(d / "preds.jsonl")] if model == "baro"
                 else [json.loads(p.read_text()) for p in sorted(d.glob("*/prediction.json"))])
        for p in preds:
            ans = answers[p["case_id"]]
            task = json.loads((VIEWS / f"{mode}-{DATASET}" / "cases" / p["case_id"] / "task.json").read_text())
            svcs = [service_of(r, task["candidate_services"]) for r in p["ranks"]]
            uniq = list(dict.fromkeys(s for s in svcs if s))
            ind = [r.strip().lower() for r in p["ranks"]]
            rows.append({"mode": mode, "model": model, "case": p["case_id"], "fault": ans["fault"],
                         "svc@1": int(uniq[:1] == [ans["service"]]), "svc@3": int(ans["service"] in uniq[:3]),
                         "ind@1": int(ind[:1] == [f"{ans['service']}_{ans['indicator']}"]),
                         "submitted": int(bool(p["ranks"])), "calls": p.get("tool_calls", 0),
                         "pivot_moves": p.get("pivot_moves", 0), "cost": (p.get("usage") or {}).get("cost_usd") or 0,
                         "wall_s": (p.get("usage") or {}).get("wall_time_s") or 0})
    import pandas as pd
    df = pd.DataFrame(rows)
    df.to_csv(RUNS / "scores.csv", index=False)
    g = df.groupby(["model", "mode"]).agg(n=("case", "size"), svc1=("svc@1", "mean"), svc3=("svc@3", "mean"),
                                           ind1=("ind@1", "mean"), submitted=("submitted", "mean"), calls=("calls", "mean"),
                                           pivot_moves=("pivot_moves", "mean"), cost=("cost", "mean"), wall_s=("wall_s", "mean"))
    print(g.round(3).to_string())
    print("\nservice AC@1 by fault (oracle -> oncall):")
    print(df.pivot_table(index=["model", "fault"], columns="mode", values="svc@1", aggfunc="mean").round(2).to_string())


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--models", nargs="+", default=["haiku", "sonnet", "opus"])
    r.add_argument("--modes", nargs="+", default=["oracle", "oncall"])
    r.add_argument("--workers", type=int, default=3)
    sub.add_parser("score")
    a = ap.parse_args()
    {"run": cmd_run, "score": cmd_score}[a.cmd](a)
