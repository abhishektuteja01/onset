"""Oracle vs on-call task views over an RCAEval blind task view (pilot).

oracle : the agent knows the exact fault start (RCAEval's inject_time) and sees
         the full 24-minute window, as in the published benchmark.
oncall : the agent knows only when a symptom alert fired. The telemetry is cut
         to [alert - B, now], so the window edges no longer give the onset away.

Both modes share one toolkit, one prompt skeleton and one candidate vocabulary,
so the only difference between them is the time information.

Usage: python pilot/oncall.py agent_tasks/re2-ob views --cases 20
"""

import argparse
import copy
import json
import os
import random
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
from RCAEval.agent.toolkit import TOOLS as RCA_TOOLS
from RCAEval.agent.toolkit import CaseToolkit, ToolError

BASELINE_S = 300  # alert baseline: the first 5 minutes of the file, all pre-fault
EVAL_EVERY_S = 60  # Prometheus default evaluation interval
FOR_EVALS = 2  # condition must hold on 2 consecutive evaluations ("for: 1m")
GROUP_WAIT_S = 30  # Alertmanager default group_wait
PIVOT_TOOLS = ("get_metric", "rank_anomalies", "search_logs", "trace_summary")


def rule_alert(series, t0, inject, label, phase):
    """First firing of a mean+3sd rule after the fault, Prometheus-style; None if it never fires."""
    s = series.dropna()
    base = s[(s.index >= t0) & (s.index < t0 + BASELINE_S)]
    if len(base) < 30:
        return None
    mu, sd = base.mean(), max(base.std(), 0.05 * abs(base.mean()), 1e-6)
    streak = 0
    # the evaluation grid has a random phase, so it is not lined up with the fault
    for t in range(int(t0 + BASELINE_S + EVAL_EVERY_S + phase), int(s.index.max()) + 1, EVAL_EVERY_S):
        recent = s[(s.index >= t - EVAL_EVERY_S) & (s.index < t)]
        streak = streak + 1 if len(recent) and recent.mean() > mu + 3 * sd else 0
        # alerts that fire before the fault are false alarms; the pilot skips them
        if streak >= FOR_EVALS and t >= inject:
            ratio = recent.mean() / mu if mu else float("inf")
            return t + GROUP_WAIT_S, f"[FIRING] {label} {ratio:.1f}x baseline for 1m"
    return None


def alert_for(case_dir, inject, rng):
    m = pd.read_csv(case_dir / "metrics.csv", usecols=lambda c: c in ("time", "frontend_latency-90", "frontend_error"))
    m = m.set_index("time").sort_index()
    t0 = m.index.min()
    phase = int(rng.uniform(0, EVAL_EVERY_S))
    fired = []
    if "frontend_latency-90" in m:
        fired.append(rule_alert(m["frontend_latency-90"].ffill(), t0, inject, "frontend p90 latency", phase))
    if "frontend_error" in m:
        fired.append(rule_alert(m["frontend_error"].ffill(), t0, inject, "frontend error rate", phase))
    fired = [f for f in fired if f]
    if fired:
        t, text = min(fired)
        return int(t), text, "slo_rule", int(m.index.max())
    # no user-facing symptom: an anomaly detector pages without naming a service
    t = inject + int(rng.uniform(60, 240))
    return t, "[FIRING] anomaly detector: unusual behaviour in the system", "fallback_detector", int(m.index.max())


def pick_cases(task_dir, n, seed):
    """n cases spread over fault types and services, the same on every run."""
    answers = [json.loads(l) for l in open(task_dir.parent / f"{task_dir.name}.answers.jsonl")]
    rng = random.Random(seed)
    by_fault = {}
    for a in answers:
        by_fault.setdefault(a["fault"], []).append(a)
    picked, faults = [], sorted(by_fault)
    for lst in by_fault.values():
        rng.shuffle(lst)
    i = 0
    while len(picked) < n:
        lst = by_fault[faults[i % len(faults)]]
        seen = {p["service"] for p in picked if p["fault"] == lst[0]["fault"]}
        nxt = next((a for a in lst if a["service"] not in seen and a not in picked), None) or next(a for a in lst if a not in picked)
        picked.append(nxt)
        i += 1
    return sorted(p["case_id"] for p in picked)


def build_views(task_dir, out_dir, n, seed):
    task_dir, out_dir = Path(task_dir), Path(out_dir)
    cases = pick_cases(task_dir, n, seed)
    rng = np.random.default_rng(seed)
    vocab_s, vocab_i = set(), set()
    for c in cases:
        t = json.loads((task_dir / "cases" / c / "task.json").read_text())
        vocab_s |= set(t["candidate_services"])
        vocab_i |= set(t["candidate_indicators"])
    meta = []
    for mode in ("oracle", "oncall"):
        view = out_dir / f"{mode}-{task_dir.name}"
        shutil.rmtree(view, ignore_errors=True)
        (view / "cases").mkdir(parents=True)
        for c in cases:
            src, dst = task_dir / "cases" / c, view / "cases" / c
            dst.mkdir()
            for f in src.iterdir():
                if f.name != "task.json":
                    os.link(f, dst / f.name)
            t = json.loads((src / "task.json").read_text())
            inject = t["inject_time"]
            t["candidate_services"], t["candidate_indicators"] = sorted(vocab_s), sorted(vocab_i)
            if mode == "oracle":
                t.update(mode="oracle", pivot_time=inject, data_start=t["standard_window"]["start"],
                         data_end=t["standard_window"]["end"])
            else:
                alert, text, source, file_end = alert_for(src, inject, rng)
                alert = min(alert, file_end - 60)  # keep at least a minute of data after a very late alert
                start = alert - int(rng.uniform(480, 600))
                now = min(alert + int(rng.uniform(30, 120)), file_end)
                t.update(mode="oncall", pivot_time=alert, alert_time=alert, alert_text=text,
                         data_start=start, data_end=now)
                meta.append({"case_id": c, "alert_source": source, "delay_s": alert - inject,
                             "now_minus_alert_s": now - alert, "window_s": now - start})
            for k in ("inject_time", "standard_window"):
                t.pop(k, None)
            (dst / "task.json").write_text(json.dumps(t, indent=1))
        shutil.copy(task_dir.parent / f"{task_dir.name}.answers.jsonl", out_dir / f"{mode}-{task_dir.name}.answers.jsonl")
        (view / "manifest.json").write_text(json.dumps({"dataset": task_dir.name, "mode": mode, "case_ids": cases}, indent=1))
    pd.DataFrame(meta).to_csv(out_dir / f"oncall-{task_dir.name}.alerts.csv", index=False)
    return cases, pd.DataFrame(meta)


# --- toolkit -----------------------------------------------------------------

def _tools():
    tools = copy.deepcopy(RCA_TOOLS)
    for t in tools:
        t["description"] = t["description"].replace("the inject time", "the pivot time").replace("inject time", "pivot time")
        if t["name"] == "describe_case":
            t["description"] = ("Overview of the case: system, what is known about when the problem started, "
                                "the telemetry window, available telemetry and candidate services. Call this first.")
        if t["name"] in PIVOT_TOOLS:
            t["parameters"]["properties"]["pivot"] = {
                "type": "integer",
                "description": "Unix seconds to split before/after at. Defaults to the case's pivot time.",
            }
    return tools


TOOLS = _tools()


class OnCallToolkit(CaseToolkit):
    """CaseToolkit over a cropped window, with a movable before/after pivot."""

    def __init__(self, case_dir):
        # CaseToolkit.__init__ reads task["inject_time"], which these views drop
        self.case_dir = case_dir
        with open(os.path.join(case_dir, "task.json")) as f:
            self.task = json.load(f)
        self.calls, self.submission, self._cache = [], None, {}
        self.default_pivot = self.inject_time = self.task["pivot_time"]
        self.window = {"start": self.task["data_start"], "end": self.task["data_end"]}

    def _crop(self, df, col):
        return df[(df[col] >= self.window["start"]) & (df[col] <= self.window["end"])].reset_index(drop=True)

    def metrics(self):
        return self._crop(super().metrics(), "time")

    def series(self, modality):
        return self._crop(super().series(modality), "time")

    def logs(self):
        return self._crop(super().logs(), "t")

    def traces(self):
        return self._crop(super().traces(), "t")

    def call(self, name, args=None):
        args = dict(args or {})
        pivot = args.pop("pivot", None) if name in PIVOT_TOOLS else None
        if pivot is not None:
            pivot = int(float(pivot))
            if not self.window["start"] < pivot < self.window["end"]:
                err = f"pivot must be inside the telemetry window {self.window['start']}..{self.window['end']}"
                self.calls.append({"seq": len(self.calls) + 1, "tool": name, "args": {**args, "pivot": pivot},
                                   "ok": False, "error": err, "result_chars": 0, "ms": 0})
                return {"error": err}
        self.inject_time = pivot or self.default_pivot
        try:
            result = super().call(name, args)
        finally:
            self.inject_time = self.default_pivot
        if pivot is not None:
            self.calls[-1]["args"]["pivot"] = pivot
        return result

    def describe_case(self):
        out = super().describe_case()
        for k in ("inject_time", "standard_window"):
            out.pop(k, None)
        out["telemetry_window"] = self.window
        out["pivot_time"] = self.default_pivot
        if self.task["mode"] == "oracle":
            out["fault_start_time"] = self.default_pivot
        else:
            out["alert"] = {"fired_at": self.task["alert_time"], "text": self.task["alert_text"]}
            out["now"] = self.window["end"]
        return out


# --- prompt ------------------------------------------------------------------

SYSTEM = """You are an SRE investigating a failure in a microservice system. Your job is to find \
the root cause: the service where the fault is, and what kind of fault it is.

You see the system only through the tools. Work like this:
1. Call describe_case to see what is known, the telemetry window and the candidate services.
2. Call rank_anomalies on each available modality (metrics, logs, trace_latency, trace_errors) to \
find what changed after the pivot time. Tools compare before vs after the pivot; pass pivot=<unix \
seconds> to compare around a different time.
3. Do not trust a single ranking. Anomaly scores are noisy: some series move in every incident \
whatever the fault, so a high score alone is not proof. Pick your 3 to 5 strongest suspect \
services and check each one's own evidence with get_metric, trace_summary(service=...) and \
search_logs(service=...). Use call_graph to tell the service where a failure starts from the \
services that only feel its effects.
4. Call submit with 5 to 10 candidates ranked most likely first. Each candidate is a service from \
candidate_services or a <service>_<indicator> metric name such as cartservice_cpu; the indicator \
(cpu, mem, diskio, socket, latency, ...) says what kind of fault you believe it is, so name the \
metric that best shows the fault first.

Take the tool calls you need to be confident; your investigation ends when submit is accepted."""


def case_prompt(task):
    w = f"Telemetry covers {task['data_start']} to {task['data_end']} (Unix seconds)."
    if task["mode"] == "oracle":
        when = (f"A fault started in the {task['system']} system at {task['pivot_time']} (Unix seconds); "
                "this time is known exactly and is the default pivot.")
    else:
        when = (f"You were paged about the {task['system']} system. An alert fired at {task['alert_time']} "
                f"(Unix seconds): \"{task['alert_text']}\". The problem started at an unknown time before "
                f"the alert. The alert time is the default pivot. It is now {task['data_end']}.")
    return f"Case {task['case_id']}: {when} {w} Investigate with the tools and submit your ranking."


def full_prompt(task):
    return SYSTEM + "\n\n" + case_prompt(task)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("task_dir")
    ap.add_argument("out_dir")
    ap.add_argument("--cases", type=int, default=20)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    cases, meta = build_views(a.task_dir, a.out_dir, a.cases, a.seed)
    print(f"{len(cases)} cases: {cases}")
    print(meta.describe().round(1).to_string())
    print(meta.alert_source.value_counts().to_string())
