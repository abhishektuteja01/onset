"""The CI eval gate (step 15, D-021): three checks that need no model, no large data and no secrets.

leaks  : build views of a fake incident set with the real view code, run the leak audit on them, and look for the
         true fault start in the text an on-call agent gets first.
replay : re-grade saved dev runs; every grade must match tests/replay/grades.json. Any change fails, up or down:
         a scorer that got too generous raises the score.
exam   : everything the model sees on the fake cases (prompts, tool list, tool results) must match
         tests/replay/exam.json. A saved run cannot get worse when a prompt changes, so replay alone would miss it.

An intended change: `onset gate --update`, and the changed grades or exam show up in the diff. A changed exam means
the baselines must be re-run before any comparison (rule 5), then `onset gate --pack` saves the new runs.
Eval code: tests/replay/runs.json.gz holds the answers of the dev cases it replays (never test cases, rule 3).
"""

import gzip
import json
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

from onset import config
from onset.agents.prompts import full_prompt
from onset.config import load_split
from onset.env.audit import audit_views
from onset.env.views import ALERT_MODES, build_views, view_dir
from onset.eval.answers import load_answers
from onset.eval.evidence import load_records
from onset.eval.score import grade
from onset.tools.toolkit import TOOLS, OnCallToolkit

RUNS, GRADES, EXAM = "runs.json.gz", "grades.json", "exam.json"

# ---- the fake incidents: cartservice's CPU steps up at INJECT, and the frontend slows down a little later ----

T0, INJECT, END = 1_708_474_000, 1_708_474_720, 1_708_475_440   # 24 min, the fault in the middle, like RCAEval
FAKE = ("fake-1", "fake-2", "fake-3", "fake-4")
# One call per tool, and per modality, so a change in any tool's result shows
CALLS = [("describe_case", {}), ("list_metrics", {}), ("get_metric", {"name": "cartservice_cpu"}),
         ("rank_anomalies", {"modality": "metrics"}), ("rank_anomalies", {"modality": "logs"}),
         ("rank_anomalies", {"modality": "trace_latency"}), ("rank_anomalies", {"modality": "trace_errors"}),
         ("search_logs", {"pattern": "timeout"}), ("trace_summary", {}), ("call_graph", {}),
         ("submit", {"ranks": ["cartservice_cpu"], "reasoning": "r"})]


def fake_cfg(cfg, root):
    """The real settings, pointed at a fake export under root/tasks and views under root/views."""
    return {**cfg, "paths": {**cfg["paths"], "agent_tasks": root / "tasks", "views": root / "views"},
            "cases": {**cfg["cases"], "dataset": "re2-ob"}}


def build_fake(cfg, root):
    """Write the fake export and build every view of it; returns the settings that point there."""
    c = fake_cfg(cfg, root)
    for i, case_id in enumerate(FAKE):
        d = root / "tasks" / "re2-ob" / "cases" / case_id
        d.mkdir(parents=True)
        rng = np.random.default_rng(i)
        t = np.arange(T0, END)
        late = t >= INJECT
        noise = lambda sd: rng.normal(0, sd, len(t)).round(3)
        pd.DataFrame({"time": t, "frontend_latency-90": 100 + noise(1) + 300 * late, "frontend_error": 0.0,
                      "frontend_cpu": 20 + noise(1), "cartservice_cpu": 30 + noise(1) + 50 * late,
                      "redis_mem": 60 + noise(1)}).to_csv(d / "metrics.csv", index=False)
        s = np.arange(T0, END, 5)
        slow = s >= INJECT
        pd.DataFrame({"timestamp": [f"{x}000000000" for x in s], "container_name": "cartservice",
                      "message": np.where(slow & (s % 2 == 0), "GetCart timeout after 200 ms", "GetCart ok")}).to_csv(
            d / "logs.csv", index=False)
        pd.DataFrame({  # one frontend span and its cartservice child per request
            "startTime": np.repeat(s, 2) * 1_000_000, "serviceName": ["frontend", "cartservice"] * len(s),
            "operationName": ["home", "GetCart"] * len(s), "spanID": range(2 * len(s)),
            "parentSpanID": [x for k in range(len(s)) for x in ("", 2 * k)],
            "duration": np.stack([np.where(slow, 250_000, 50_000), np.where(slow, 200_000, 4_000)], 1).ravel(),
            "statusCode": np.stack([slow * 0, np.where(slow & (s % 3 == 0), 14, 0)], 1).ravel(),
        }).to_csv(d / "traces.csv", index=False)
        b = np.arange(T0, END, 15)
        hot = b >= INJECT
        pd.DataFrame({"time": b, "cartservice_1": 3 - 2 * hot + b % 2, "cartservice_2": 2 * hot}).to_csv(
            d / "logts.csv", index=False)
        pd.DataFrame({"time": b, "cartservice_GetCart": 4 + b % 3 + 196 * hot}).to_csv(d / "tracets_lat.csv", index=False)
        pd.DataFrame({"time": b, "cartservice_GetCart": 1.0 * hot}).to_csv(d / "tracets_err.csv", index=False)
        (d / "log_templates.json").write_text(json.dumps({"1": {"template": "cartservice GetCart ok"},
                                                          "2": {"template": "cartservice GetCart timeout"}}))
        (d / "task.json").write_text(json.dumps({
            "case_id": case_id, "dataset": "re2-ob", "system": "Online Boutique", "inject_time": INJECT,
            "standard_window": {"start": INJECT - 600, "end": INJECT + 600},
            "files": {f: f"{f}.csv" for f in ("metrics", "logs", "logts", "traces", "tracets_lat", "tracets_err")}
            | {"log_templates": "log_templates.json"},
            "candidate_services": ["cartservice", "frontend", "redis"],
            "candidate_indicators": ["cartservice_cpu", "frontend_cpu", "frontend_error", "frontend_latency", "redis_mem"]}))
    build_views(c, list(FAKE))
    return c


def cases(c, mode):
    return sorted((view_dir(c, mode) / "cases").iterdir())


def check_leaks(c):
    """Problems in the fake incidents' built views; empty means clean."""
    problems = audit_views(c)
    for mode in ALERT_MODES:
        if [d.name for d in cases(c, mode)] != list(FAKE):
            problems.append(f"{mode}: expected {len(FAKE)} paged fake cases, got {len(cases(c, mode))}")
        for d in cases(c, mode):
            tk = OnCallToolkit(d)
            if str(INJECT) in full_prompt(tk.task) + json.dumps(tk.call("describe_case")):
                problems.append(f"{mode}/{d.name}: the prompt or describe_case shows the fault start")
    return problems


def exam(c):
    """What the model sees on the fake cases, readable in a diff."""
    tk = OnCallToolkit(cases(c, "oncall")[0])
    return {"prompts": {f"{m}/{d.name}": full_prompt(json.loads((d / "task.json").read_text())).split("\n")
                        for m in ALERT_MODES for d in cases(c, m)},
            "tools": TOOLS,
            "loop": {k: c["local"][k] for k in ("max_steps", "submit_retries")},
            "results": [{"call": name, "args": args, "result": tk.call(name, args)} for name, args in CALLS]}


def pack(cfg):
    """The [gate] model's on-call dev runs with their answers, as one dict (needs runs/ and views/, so laptop only)."""
    out = {"model": cfg["gate"]["model"], "services": {}, "answers": {}, "runs": []}
    for ds, ids in load_split(cfg)["dev"].items():
        c = config.scoped(cfg, "dev", ds)
        answers, run_dir = load_answers(c), c["paths"]["runs"] / f"oncall-{out['model']}"
        for f in sorted(run_dir.glob("r*/*/prediction.json")):
            p = json.loads(f.read_text())
            case = p["case_id"]
            if case not in ids:
                raise SystemExit(f"{f}: {case} is not a dev case")
            if ds not in out["services"]:
                task = json.loads((view_dir(c, "oncall") / "cases" / case / "task.json").read_text())
                out["services"][ds] = task["candidate_services"]
            out["answers"][case] = {k: answers[case][k] for k in ("service", "fault", "indicator")}
            out["runs"].append({"case": case, "dataset": ds, "rep": f.parent.parent.name, "ranks": p["ranks"],
                                "dropped_seqs": p.get("dropped_seqs") or [], "records": load_records(f.parent)})
    if not out["runs"]:
        raise SystemExit(f"no dev on-call runs of {out['model']} to pack")
    return out


def replay(saved, ev):
    """{"<case>/<repeat>": grades} for every saved run, by the scorer as it is now."""
    return {f"{r['case']}/{r['rep']}": grade(r, r["records"], saved["answers"][r["case"]],
                                             saved["services"][r["dataset"]], ev) for r in saved["runs"]}


def diff(old, new, path=""):
    """Every place two JSON values differ, as readable lines."""
    if isinstance(old, dict) and isinstance(new, dict):
        return [x for k in sorted(old.keys() | new.keys(), key=str)
                for x in diff(old.get(k, "(absent)"), new.get(k, "(absent)"), f"{path}/{k}")]
    if isinstance(old, list) and isinstance(new, list) and len(old) == len(new):
        return [x for i, (a, b) in enumerate(zip(old, new)) for x in diff(a, b, f"{path}/{i}")]
    return [] if old == new else [f"{path}: {str(old)[:120]} -> {str(new)[:120]}"]


def dump(path, obj):
    """JSON with one line per top-level item for grades (a changed run is a one-line diff), indented for the exam."""
    if path.name == GRADES:
        text = "{\n" + ",\n".join(f"{json.dumps(k)}: {json.dumps(v)}" for k, v in sorted(obj.items())) + "\n}\n"
    else:
        text = json.dumps(obj, indent=1) + "\n"
    path.write_text(text)


def run(cfg, folder, update=False):
    """{check: problems} for the three checks. update rewrites the expected grades and exam; leaks always count."""
    saved = json.loads(gzip.decompress((folder / RUNS).read_bytes()))
    with tempfile.TemporaryDirectory() as tmp:
        c = build_fake(cfg, Path(tmp))
        problems = {"leaks": check_leaks(c)}
        now = {GRADES: replay(saved, cfg["evidence"]), EXAM: json.loads(json.dumps(exam(c)))}
    for name, file in (("replay", GRADES), ("exam", EXAM)):
        if update:
            dump(folder / file, now[file])
        problems[name] = diff(json.loads((folder / file).read_text()), now[file])
    return problems


def write_pack(cfg, folder):
    folder.mkdir(parents=True, exist_ok=True)
    data = pack(cfg)
    (folder / RUNS).write_bytes(gzip.compress(json.dumps(data).encode(), mtime=0))  # same runs, same bytes
    return data
