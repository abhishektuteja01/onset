"""Build the oracle and on-call views of a blind RCAEval export.

oracle : the agent knows the exact fault start and sees fault start +/- 10 min (the published setup).
oncall : the agent knows only when an alert fired; telemetry is cut to [alert - B, alert + A].

Step 3 ablation arms, on the on-call cases:
exact     : the exact fault start, but only the on-call window. Cases whose start falls outside it are dropped.
widedelay : like oncall, but the page fires 1-8 min after the fault at random, so the delay can't be guessed.

All views share one toolkit, one prompt skeleton and one candidate list, so the only
difference between them is the time information.
"""

import hashlib
import json
import os
import shutil

import numpy as np
import pandas as pd
from RCAEval.agent.toolkit import to_seconds

from onset.env.alerts import alert_for

MODES = ("oracle", "oncall", "exact", "widedelay")  # oncall before exact: exact reuses its windows
KNOWN_START = ("oracle", "exact")  # modes told the true fault start
ALERT_MODES = ("oncall", "widedelay")  # modes that start from a page
LEAKY_KEYS = ("inject_time", "standard_window")

# Files with a time axis, and the column the toolkit reads time from.
# Series files are gap-filled before cropping, the way the toolkit fills them, so a gap at the
# window edge takes its value from before the window, exactly as it did on the full file.
SERIES_FILES = {"metrics.csv": "time", "logts.csv": "time", "tracets_lat.csv": "time", "tracets_err.csv": "time"}
ROW_FILES = {"metrics_raw.csv": "time", "logs.csv": "timestamp", "traces.csv": "startTime"}


def view_dir(cfg, mode):
    return cfg["paths"]["views"] / f"{mode}-{cfg['cases']['dataset']}"


def case_rng(seed, case_id, stream=0):
    """A random stream owned by one case, so its page and window don't depend on which other cases are built."""
    h = int.from_bytes(hashlib.sha256(case_id.encode()).digest()[:8], "big")
    return np.random.default_rng([seed, stream, h])


def in_window(times, start, end):
    t = to_seconds(times)
    return (t >= start) & (t <= end)


def write_cropped(src, dst, start, end):
    """Copy a case's files into dst, cut to [start, end], so no file shows where the fault sits."""
    for f in src.iterdir():
        if f.name == "task.json":
            continue
        if f.name in SERIES_FILES:
            d = pd.read_csv(f)
            if f.name == "metrics.csv":
                d = d.replace([np.inf, -np.inf], np.nan)
            d = d.ffill()
            d[in_window(d[SERIES_FILES[f.name]], start, end)].to_csv(dst / f.name, index=False)
        elif f.name in ROW_FILES:
            d = pd.read_csv(f, dtype=str, keep_default_na=False)
            d[in_window(d[ROW_FILES[f.name]], start, end)].to_csv(dst / f.name, index=False)
        else:  # no time axis (log_templates.json)
            os.link(f, dst / f.name)


def build_views(cfg, cases, modes=MODES):
    """Write the views for `cases`; returns a DataFrame with one row per case's on-call page."""
    task_dir = cfg["paths"]["agent_tasks"] / cfg["cases"]["dataset"]
    out_dir = cfg["paths"]["views"]
    w, seed, arms = cfg["window"], cfg["cases"]["seed"], cfg["arms"]
    rngs = {c: case_rng(seed, c) for c in cases}  # page, then on-call window
    arm_rngs = {c: case_rng(seed, c, stream=1) for c in cases}  # own stream: arms never shift on-call draws
    # one candidate list for the whole system (every exported case), so any case set gets the same list (D-004)
    vocab_s, vocab_i = set(), set()
    for f in (task_dir / "cases").glob("*/task.json"):
        t = json.loads(f.read_text())
        vocab_s |= set(t["candidate_services"])
        vocab_i |= set(t["candidate_indicators"])
    pages = {}  # the on-call page for each case, drawn once
    for c in cases:
        inject = json.loads((task_dir / "cases" / c / "task.json").read_text())["inject_time"]
        pages[c] = alert_for(task_dir / "cases" / c, inject, rngs[c], cfg)
    meta, windows = {}, {}  # windows: each case's on-call (start, now), reused by the exact arm
    if "exact" in modes and "oncall" not in modes:
        raise SystemExit("exact reuses the on-call windows: build it together with oncall")
    for mode in sorted(modes, key=MODES.index):
        view = view_dir(cfg, mode)
        shutil.rmtree(view, ignore_errors=True)
        (view / "cases").mkdir(parents=True)
        kept = []
        for c in cases:
            src, dst = task_dir / "cases" / c, view / "cases" / c
            t = json.loads((src / "task.json").read_text())
            inject = t["inject_time"]
            t["candidate_services"], t["candidate_indicators"] = sorted(vocab_s), sorted(vocab_i)
            if mode == "oracle":
                t.update(mode="oracle", pivot_time=inject, data_start=t["standard_window"]["start"],
                         data_end=t["standard_window"]["end"])
            elif mode == "oncall":
                p = pages[c]
                meta.setdefault(c, {"case_id": c}).update(alert_source=p["source"], early_rule=p["early_rule"],
                                                          early_detector=p["early_detector"])
                if p["alert_time"] is None:  # monitoring never paged: no on-call case (D-005)
                    continue
                alert = min(p["alert_time"], p["file_end"] - w["min_tail_s"])
                start = alert - int(rngs[c].uniform(*w["before_alert_s"]))
                now = min(alert + int(rngs[c].uniform(*w["after_alert_s"])), p["file_end"])
                windows[c] = (start, now)
                t.update(mode="oncall", pivot_time=alert, alert_time=alert, alert_text=p["alert_text"],
                         data_start=start, data_end=now)
                meta[c].update(delay_s=alert - inject, now_minus_alert_s=now - alert,
                               window_s=now - start, onset_in_window=start <= inject)
            elif mode == "exact":
                if c not in windows or not windows[c][0] < inject < windows[c][1]:
                    continue  # no page, or the start is outside the on-call window: nothing to compare
                t.update(mode="exact", pivot_time=inject, data_start=windows[c][0], data_end=windows[c][1])
            else:  # widedelay
                p = pages[c]
                if p["alert_time"] is None:  # keep the on-call case set; there is no page text to reuse
                    continue
                alert = min(inject + int(arm_rngs[c].uniform(*arms["wide_delay_s"])), p["file_end"] - w["min_tail_s"])
                start = alert - int(arm_rngs[c].uniform(*arms["wide_before_alert_s"]))
                now = min(alert + int(arm_rngs[c].uniform(*w["after_alert_s"])), p["file_end"])
                t.update(mode="widedelay", pivot_time=alert, alert_time=alert, alert_text=p["alert_text"],
                         data_start=start, data_end=now)
                meta.setdefault(c, {"case_id": c})["wide_delay_s"] = alert - inject
            for k in LEAKY_KEYS:
                t.pop(k, None)
            dst.mkdir()
            (dst / "task.json").write_text(json.dumps(t, indent=1))
            write_cropped(src, dst, t["data_start"], t["data_end"])
            kept.append(c)
        (view / "manifest.json").write_text(json.dumps({"dataset": task_dir.name, "mode": mode, "case_ids": kept}, indent=1))
    meta = pd.DataFrame(list(meta.values()))
    meta.to_csv(out_dir / f"oncall-{task_dir.name}.alerts.csv", index=False)
    return meta
