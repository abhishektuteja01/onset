"""Leak checks on views: cropping, built-view audit, and the rule that answers stay in eval code."""

import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

from conftest import needs
from onset import config
from onset.env.audit import audit_views
from onset.env.views import view_dir, write_cropped

CFG = config.load()
PKG = Path(__file__).resolve().parent.parent / "onset"


def test_crop_keeps_only_the_window_and_fills_edge_gaps_from_before(tmp_path):
    src, dst = tmp_path / "src", tmp_path / "dst"
    src.mkdir(), dst.mkdir()
    T0 = 1_708_474_000  # realistic Unix seconds, so ns and us timestamps scale correctly
    t = np.arange(T0, T0 + 100, dtype=float)
    cpu = np.full(100, 5.0)
    cpu[40:60] = np.nan  # a gap that starts before the window and runs past its start
    pd.DataFrame({"time": t, "svc_cpu": cpu}).to_csv(src / "metrics.csv", index=False)
    pd.DataFrame({"timestamp": (t * 1e9).astype("int64").astype(str), "message": "hello, world"}).to_csv(
        src / "logs.csv", index=False)
    pd.DataFrame({"startTime": (t * 1e6).astype("int64"), "serviceName": "svc"}).to_csv(src / "traces.csv", index=False)
    (src / "log_templates.json").write_text("{}")

    write_cropped(src, dst, T0 + 50, T0 + 80)

    m = pd.read_csv(dst / "metrics.csv")
    assert (m.time.min(), m.time.max()) == (T0 + 50, T0 + 80)
    assert m.svc_cpu.notna().all() and (m.svc_cpu == 5.0).all()  # gap filled from before the window
    logs = pd.read_csv(dst / "logs.csv")
    assert len(logs) == 31 and logs.message.iloc[0] == "hello, world"
    assert pd.read_csv(dst / "traces.csv").startTime.between((T0 + 50) * 1e6, (T0 + 80) * 1e6).all()
    assert (dst / "log_templates.json").exists()


@needs(view_dir(CFG, "oncall"))
def test_built_views_pass_the_leak_audit():
    assert audit_views(CFG) == []


@needs(view_dir(CFG, "oncall"))
def test_alert_never_fires_in_the_last_minute_of_the_file():
    raw = CFG["paths"]["agent_tasks"] / CFG["cases"]["dataset"] / "cases"
    for case in (view_dir(CFG, "oncall") / "cases").iterdir():
        t = json.loads((case / "task.json").read_text())
        file_end = pd.read_csv(raw / case.name / "metrics.csv", usecols=["time"]).time.max()
        assert t["alert_time"] <= file_end - CFG["window"]["min_tail_s"]
        assert t["data_start"] < t["alert_time"] < t["data_end"]


def test_only_eval_code_opens_the_answers():
    """Rule 1: nothing outside onset/eval (and the offline audit) touches the answers file."""
    allowed = {PKG / "eval", PKG / "env" / "audit.py"}
    for f in PKG.rglob("*.py"):
        if any(f == a or a in f.parents for a in allowed):
            continue
        assert not re.search(r"answers", f.read_text()), f"{f.relative_to(PKG)} mentions answers"
