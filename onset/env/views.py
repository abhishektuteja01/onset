"""Build the oracle and on-call views of a blind RCAEval export.

oracle : the agent knows the exact fault start and sees fault start +/- 10 min (the published setup).
oncall : the agent knows only when an alert fired; telemetry is cut to [alert - B, alert + A].

Both views share one toolkit, one prompt skeleton and one candidate list, so the only
difference between them is the time information.
"""

import json
import os
import shutil

import numpy as np
import pandas as pd
from RCAEval.agent.toolkit import to_seconds

from onset.env.alerts import alert_for

MODES = ("oracle", "oncall")
LEAKY_KEYS = ("inject_time", "standard_window")

# Files with a time axis, and the column the toolkit reads time from.
# Series files are gap-filled before cropping, the way the toolkit fills them, so a gap at the
# window edge takes its value from before the window, exactly as it did on the full file.
SERIES_FILES = {"metrics.csv": "time", "logts.csv": "time", "tracets_lat.csv": "time", "tracets_err.csv": "time"}
ROW_FILES = {"metrics_raw.csv": "time", "logs.csv": "timestamp", "traces.csv": "startTime"}


def view_dir(cfg, mode):
    return cfg["paths"]["views"] / f"{mode}-{cfg['cases']['dataset']}"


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


def build_views(cfg, cases):
    """Write both views for `cases`; returns a DataFrame with one row per on-call alert."""
    task_dir = cfg["paths"]["agent_tasks"] / cfg["cases"]["dataset"]
    out_dir = cfg["paths"]["views"]
    w = cfg["window"]
    rng = np.random.default_rng(cfg["cases"]["seed"])
    vocab_s, vocab_i = set(), set()
    for c in cases:
        t = json.loads((task_dir / "cases" / c / "task.json").read_text())
        vocab_s |= set(t["candidate_services"])
        vocab_i |= set(t["candidate_indicators"])
    meta = []
    for mode in MODES:
        view = view_dir(cfg, mode)
        shutil.rmtree(view, ignore_errors=True)
        (view / "cases").mkdir(parents=True)
        for c in cases:
            src, dst = task_dir / "cases" / c, view / "cases" / c
            dst.mkdir()
            t = json.loads((src / "task.json").read_text())
            inject = t["inject_time"]
            # one candidate list for every case, so the list carries no hint (D-004)
            t["candidate_services"], t["candidate_indicators"] = sorted(vocab_s), sorted(vocab_i)
            if mode == "oracle":
                t.update(mode="oracle", pivot_time=inject, data_start=t["standard_window"]["start"],
                         data_end=t["standard_window"]["end"])
            else:
                alert, text, source, file_end = alert_for(src, inject, rng, cfg)
                alert = min(alert, file_end - w["min_tail_s"])
                start = alert - int(rng.uniform(*w["before_alert_s"]))
                now = min(alert + int(rng.uniform(*w["after_alert_s"])), file_end)
                t.update(mode="oncall", pivot_time=alert, alert_time=alert, alert_text=text,
                         data_start=start, data_end=now)
                meta.append({"case_id": c, "alert_source": source, "delay_s": alert - inject,
                             "now_minus_alert_s": now - alert, "window_s": now - start})
            for k in LEAKY_KEYS:
                t.pop(k, None)
            (dst / "task.json").write_text(json.dumps(t, indent=1))
            write_cropped(src, dst, t["data_start"], t["data_end"])
        (view / "manifest.json").write_text(json.dumps({"dataset": task_dir.name, "mode": mode, "case_ids": cases}, indent=1))
    meta = pd.DataFrame(meta)
    meta.to_csv(out_dir / f"oncall-{task_dir.name}.alerts.csv", index=False)
    return meta
