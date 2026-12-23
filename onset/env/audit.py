"""Leak audit: every way the fault start or the answer could reach an agent.

audit_raw checks the blind export, per case:
  1. where inject_time sits inside each telemetry file's time span (the midpoint leak)
  2. log lines that name a fault-injection tool
  3. candidate_indicators that differ between cases and line up with the answer
"""

import json
import re
from collections import Counter

import pandas as pd

from onset.eval.answers import load_answers

INJECT_WORDS = re.compile(r"chaos|stress-ng|stressng|\bstress\b|tc qdisc|netem|pumba|toxiproxy|\binject|\bfault", re.I)  # \b: "DefaultErrorHandler" is not a fault word


def span(path, col, scale):
    s = pd.read_csv(path, usecols=[col])[col]
    s = pd.to_numeric(s, errors="coerce").dropna() / scale
    return s.min(), s.max()


def audit_raw(cfg):
    task_dir = cfg["paths"]["agent_tasks"] / cfg["cases"]["dataset"]
    answers = load_answers(cfg)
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
        if any(m.startswith(a["service"] + "_") for m in union - s):
            leaks["root service has a missing indicator"] += 1
        key = f"{a['service']}_{a['indicator']}"
        if key in s and sum(1 for x in ind_sets.values() if key in x) < len(ind_sets) / 2:
            leaks["answer indicator is a rare column"] += 1
    print("   answer-linked patterns:", dict(leaks) or "none")
    missing_by_fault = Counter()
    for cid, s in ind_sets.items():
        for m in union - s:
            missing_by_fault[(answers[cid]["fault"], m.split("_", 1)[1])] += 1
    print("   most common (fault, missing indicator type):", missing_by_fault.most_common(8))
    df.to_csv(task_dir.parent / f"{task_dir.name}.leak_audit.csv", index=False)
    return df


def audit_views(cfg, modes=None):
    """Check every built view for leaks. Returns a list of problems; empty means clean.

    1. no answers file anywhere under views/
    2. no task.json carries inject_time or standard_window
    3. every case shares one candidate list (D-004)
    4. every file's time range sits inside the case's [data_start, data_end]
    5. every alert (oncall, widedelay) sits inside its window and not in the file's last min_tail_s seconds
    6. no page names a service other than the system's entry service (D-005)
    7. the true fault start does not sit at a fixed spot inside the paged windows (also printed)
    """
    from onset.env.alerts import entry_service
    from onset.env.views import ALERT_MODES, MODES, ROW_FILES, SERIES_FILES, LEAKY_KEYS, view_dir
    from RCAEval.agent.toolkit import to_seconds

    from onset.config import load_split

    root = cfg["paths"]["views"]
    split = load_split(cfg) if cfg.get("set") else None
    entry = entry_service(cfg)
    problems = [f"answers file in views: {p}" for p in root.rglob("*answers*")]
    raw_dir = cfg["paths"]["agent_tasks"] / cfg["cases"]["dataset"] / "cases"
    for mode in modes or MODES:
        view = view_dir(cfg, mode)
        if not view.exists():
            problems.append(f"missing view {view}")
            continue
        lists, positions = set(), []
        if split:  # rule 3: a split's views hold only that split's cases
            own = set(split[cfg["set"]].get(cfg["cases"]["dataset"], []))
            problems += [f"{mode}/{c.name}: not a {cfg['set']} case" for c in (view / "cases").iterdir() if c.name not in own]
        for case in sorted((view / "cases").iterdir()):
            t = json.loads((case / "task.json").read_text())
            problems += [f"{mode}/{case.name}: task.json has {k}" for k in LEAKY_KEYS if k in t]
            lists.add((tuple(t["candidate_services"]), tuple(t["candidate_indicators"])))
            start, end = t["data_start"], t["data_end"]
            for name, col in {**SERIES_FILES, **ROW_FILES}.items():
                if not (case / name).exists():
                    continue
                ts = to_seconds(pd.read_csv(case / name, usecols=[col], dtype=str)[col]).dropna()
                if len(ts) and (ts.min() < start or ts.max() > end):
                    problems.append(f"{mode}/{case.name}/{name}: data {ts.min():.0f}..{ts.max():.0f} "
                                    f"outside window {start}..{end}")
            if mode in ALERT_MODES and (raw_dir / case.name / "task.json").exists():
                inject = json.loads((raw_dir / case.name / "task.json").read_text())["inject_time"]
                positions.append((inject - start) / (end - start))
                file_end = pd.read_csv(raw_dir / case.name / "metrics.csv", usecols=["time"])["time"].max()
                if t["alert_time"] > file_end - cfg["window"]["min_tail_s"]:
                    problems.append(f"{mode}/{case.name}: alert fires in the last {cfg['window']['min_tail_s']} s of the file")
                named = [s for s in t["candidate_services"] if s != entry
                         and re.search(rf"(?<![\w-]){re.escape(s)}(?![\w-])", t["alert_text"])]
                if named:
                    problems.append(f"{mode}/{case.name}: page names {named}")
                if not start < t["alert_time"] < end:
                    problems.append(f"{mode}/{case.name}: alert {t['alert_time']} outside window {start}..{end}")
        if len(lists) > 1:
            problems.append(f"{mode}: cases have {len(lists)} different candidate lists")
        if positions:
            p = pd.Series(positions)
            print(f"{mode}: fault position inside the window (0 = start, 1 = end): "
                  f"min {p.min():.2f}, median {p.median():.2f}, max {p.max():.2f}, sd {p.std():.2f}")
            if len(p) >= 3 and p.std() < cfg["window"]["min_position_sd"]:
                problems.append(f"{mode}: the fault sits at the same spot in every window ({p.median():.2f})")
    print(f"view audit: {len(problems)} problem(s)")
    for p in problems:
        print("  -", p)
    return problems


def audit_split(cfg):
    """Check the frozen split. Returns a list of problems; empty means clean.

    1. every in-system (fault, service) cell has exactly one test, one dev and one train case
    2. every held-out system case is test
    3. no case that already had a run (seen) is test
    """
    from onset.config import load_split

    split, s = load_split(cfg), cfg["split"]
    where = {cid: k for k in ("test", "dev", "train") for ids in split[k].values() for cid in ids}
    problems = [f"seen case {c} is test" for c in split["seen"] if where.get(c) == "test"]
    for ds in s["in_system"]:
        cells = {}
        for cid, a in load_answers(cfg, ds).items():
            cells.setdefault((a["fault"], a["service"]), []).append(where.get(cid))
        problems += [f"{ds} cell {cell}: {sorted(map(str, ks))}" for cell, ks in cells.items()
                     if sorted(map(str, ks)) != ["dev", "test", "train"]]
    for ds in s["heldout"]:
        problems += [f"{ds}/{c} is {where.get(c)}, not test" for c in load_answers(cfg, ds) if where.get(c) != "test"]
    print(f"split audit: {len(problems)} problem(s)")
    for p in problems:
        print("  -", p)
    return problems
