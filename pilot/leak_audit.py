"""Leak audit for an RCAEval blind task view.

Checks, per case, every way the fault onset or the answer could reach an agent
that is not given inject_time:
  1. where inject_time sits inside each telemetry file's time span (midpoint leak)
  2. log lines that name a fault-injection tool
  3. candidate_indicators that differ between cases and line up with the answer

Usage: python pilot/leak_audit.py agent_tasks/re2-ob
"""

import json
import re
import sys
from collections import Counter
from pathlib import Path

import pandas as pd

INJECT_WORDS = re.compile(r"chaos|stress-ng|stressng|\bstress\b|tc qdisc|netem|pumba|toxiproxy|inject|fault", re.I)


def span(path, col, scale):
    s = pd.read_csv(path, usecols=[col])[col]
    s = pd.to_numeric(s, errors="coerce").dropna() / scale
    return s.min(), s.max()


def main(task_dir):
    task_dir = Path(task_dir)
    answers = {}
    with open(task_dir.parent / f"{task_dir.name}.answers.jsonl") as f:
        for line in f:
            a = json.loads(line)
            answers[a["case_id"]] = a
    rows, ind_sets = [], {}
    for case in sorted((task_dir / "cases").iterdir()):
        t = json.loads((case / "task.json").read_text())
        inj = t["inject_time"]
        r = {"case": t["case_id"], "service": answers[t["case_id"]]["service"], "fault": answers[t["case_id"]]["fault"]}
        lo, hi = span(case / "metrics.csv", "time", 1)
        r["metrics_pre_s"], r["metrics_post_s"], r["metrics_pos"] = inj - lo, hi - inj, (inj - lo) / (hi - lo)
        if (case / "logs.csv").exists():
            lo, hi = span(case / "logs.csv", "timestamp", 1e9)
            r["logs_pos"] = (inj - lo) / (hi - lo)
            msgs = pd.read_csv(case / "logs.csv", usecols=["message"])["message"].astype(str)
            r["inject_word_lines"] = int(msgs.str.contains(INJECT_WORDS).sum())
        if (case / "traces.csv").exists():
            lo, hi = span(case / "traces.csv", "startTime", 1e6)
            r["traces_pos"] = (inj - lo) / (hi - lo)
        rows.append(r)
        ind_sets[t["case_id"]] = set(t["candidate_indicators"])

    df = pd.DataFrame(rows)
    pd.set_option("display.width", 160)
    print(f"cases: {len(df)}")
    print("\n1. inject_time position inside each file's span (0 = start, 1 = end)")
    print(df[[c for c in ("metrics_pos", "logs_pos", "traces_pos") if c in df]].describe().round(3).to_string())
    print("\nseconds of metrics before / after inject_time")
    print(df[["metrics_pre_s", "metrics_post_s"]].describe().round(1).to_string())

    if "inject_word_lines" in df:
        hits = df[df.inject_word_lines > 0]
        print(f"\n2. cases with log lines naming an injection tool: {len(hits)}/{len(df)}")
        if len(hits):
            print(hits[["case", "service", "fault", "inject_word_lines"]].head(10).to_string(index=False))

    union = set().union(*ind_sets.values())
    print(f"\n3. candidate indicators: union {len(union)}, per case {Counter(len(s) for s in ind_sets.values())}")
    leaks = Counter()
    for cid, s in ind_sets.items():
        a = answers[cid]
        missing = union - s
        if any(m.startswith(a["service"] + "_") for m in missing):
            leaks["root service has a missing indicator"] += 1
        if f"{a['service']}_{a['indicator']}" in s and sum(1 for x in ind_sets.values() if f"{a['service']}_{a['indicator']}" in x) < len(ind_sets) / 2:
            leaks["answer indicator is a rare column"] += 1
    print("   answer-linked patterns:", dict(leaks) or "none")
    missing_by_fault = Counter()
    for cid, s in ind_sets.items():
        for m in union - s:
            missing_by_fault[(answers[cid]["fault"], m.split("_", 1)[1])] += 1
    print("   most common (fault, missing indicator type):", missing_by_fault.most_common(8))
    df.to_csv(task_dir.parent / f"{task_dir.name}.leak_audit.csv", index=False)


if __name__ == "__main__":
    main(sys.argv[1])
