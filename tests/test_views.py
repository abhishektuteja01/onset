"""Leak checks on views: cropping, built-view audit, and the rule that answers stay in eval code."""

import json
import re
from pathlib import Path

import numpy as np
import pytest
import pandas as pd

from conftest import needs
from onset import config
from onset.env.audit import audit_views
from onset.env.views import build_views, view_dir, write_cropped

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


def test_only_eval_code_opens_the_answers():
    """Rule 1: nothing outside onset/eval (and the offline audit) touches the answers file."""
    allowed = {PKG / "eval", PKG / "env" / "audit.py"}
    for f in PKG.rglob("*.py"):
        if any(f == a or a in f.parents for a in allowed):
            continue
        assert not re.search(r"answers", f.read_text()), f"{f.relative_to(PKG)} mentions answers"


def test_no_page_means_no_oncall_case(tmp_path):
    """A flat case where nothing fires gets no made-up page: it stays in oracle and leaves on-call."""
    cfg = {**CFG, "paths": {**CFG["paths"], "agent_tasks": tmp_path / "tasks", "views": tmp_path / "views"},
           "cases": {**CFG["cases"], "dataset": "ds"}, "systems": {"ds": "frontend"}}
    case = tmp_path / "tasks" / "ds" / "cases" / "c1"
    case.mkdir(parents=True)
    T0 = 1_708_474_000
    t = np.arange(T0, T0 + 1200, dtype=float)
    flat = np.where(np.arange(1200) % 2 == 0, 99.0, 101.0)
    pd.DataFrame({"time": t, "frontend_latency-90": flat, "frontend_error": flat * 0, "cartservice_cpu": flat,
                  "redis_cpu": flat}).to_csv(
        case / "metrics.csv", index=False)
    (case / "task.json").write_text(json.dumps({
        "inject_time": T0 + 600, "standard_window": {"start": T0, "end": T0 + 1200},
        "candidate_services": ["cartservice", "redis"], "candidate_indicators": ["cpu"]}))

    meta = build_views(cfg, ["c1"])

    assert meta.alert_source.tolist() == ["no_page"]
    assert not (view_dir(cfg, "oncall") / "cases" / "c1").exists()
    assert json.loads((view_dir(cfg, "oncall") / "manifest.json").read_text())["case_ids"] == []
    assert (view_dir(cfg, "oracle") / "cases" / "c1").exists()


def test_new_arms_leave_oncall_view_unchanged(tmp_path):
    """Rule 5: adding the step 3 arms must not move any on-call page or window, or old and new
    on-call numbers stop being comparable without any error."""
    T0 = 1_708_474_000
    cases = ["c1", "c2", "c3"]
    rng = np.random.default_rng(0)
    for i, c in enumerate(cases):
        case = tmp_path / "tasks" / "ds" / "cases" / c
        case.mkdir(parents=True)
        t = np.arange(T0, T0 + 1440, dtype=float)
        lat = 100 + rng.normal(0, 1, 1440)
        lat[720:] += 300  # users feel the fault: the rule pages a few minutes after it
        pd.DataFrame({"time": t, "frontend_latency-90": lat, "frontend_error": np.zeros(1440),
                      "cartservice_cpu": 50 + rng.normal(0, 1, 1440)}).to_csv(
            case / "metrics.csv", index=False)
        (case / "task.json").write_text(json.dumps({
            "case_id": c, "inject_time": T0 + 720, "standard_window": {"start": T0 + 120, "end": T0 + 1320},
            "candidate_services": ["cartservice"], "candidate_indicators": ["cpu"]}))

    def oncall_tasks(modes, out):
        cfg = {**CFG, "paths": {**CFG["paths"], "agent_tasks": tmp_path / "tasks", "views": tmp_path / out},
               "cases": {**CFG["cases"], "dataset": "ds"}, "systems": {"ds": "frontend"}}
        build_views(cfg, cases, modes)
        assert (view_dir(cfg, "widedelay") / "cases").exists() == ("widedelay" in modes)
        return {c: json.loads((view_dir(cfg, "oncall") / "cases" / c / "task.json").read_text()) for c in cases}

    assert oncall_tasks(("oracle", "oncall"), "before") == oncall_tasks(
        ("widedelay", "oracle", "oncall", "exact"), "after")  # arm draws first: a shared stream would show


def test_missing_alert_column_stops_the_build(tmp_path):
    """A system whose entry service is named differently must fail, not silently page every case
    through the detector (that would change every on-call result with no warning)."""
    case = tmp_path / "tasks" / "ds" / "cases" / "c1"
    case.mkdir(parents=True)
    T0 = 1_708_474_000
    t = np.arange(T0, T0 + 1200, dtype=float)
    pd.DataFrame({"time": t, "front-end_latency-90": 100.0, "front-end_error": 0.0, "carts_cpu": 50.0}).to_csv(
        case / "metrics.csv", index=False)
    (case / "task.json").write_text(json.dumps({
        "inject_time": T0 + 600, "standard_window": {"start": T0, "end": T0 + 1200},
        "candidate_services": ["carts", "front-end"], "candidate_indicators": ["cpu"]}))
    cfg = {**CFG, "paths": {**CFG["paths"], "agent_tasks": tmp_path / "tasks", "views": tmp_path / "views"},
           "cases": {**CFG["cases"], "dataset": "ds"}, "systems": {"ds": "frontend"}}  # wrong entry name

    with pytest.raises(KeyError, match="no alert column"):
        build_views(cfg, ["c1"])


def test_case_exam_independent_of_case_set(tmp_path):
    """A case's exam (page, window, candidate lists) must not depend on which other cases are built with it,
    or the same dev/test case quietly gets a different exam in each build, and a small build's
    candidate list could hint at the answer (D-004)."""
    T0 = 1_708_474_000
    cases = ["c1", "c2", "c3"]
    rng = np.random.default_rng(0)
    for i, c in enumerate(cases):
        case = tmp_path / "tasks" / "ds" / "cases" / c
        case.mkdir(parents=True)
        t = np.arange(T0, T0 + 1440, dtype=float)
        lat = 100 + rng.normal(0, 1, 1440)
        lat[720:] += 300
        pd.DataFrame({"time": t, "frontend_latency-90": lat, "frontend_error": np.zeros(1440),
                      "cartservice_cpu": 50 + rng.normal(0, 1, 1440)}).to_csv(case / "metrics.csv", index=False)
        (case / "task.json").write_text(json.dumps({
            "case_id": c, "inject_time": T0 + 720, "standard_window": {"start": T0 + 120, "end": T0 + 1320},
            "candidate_services": ["cartservice"], "candidate_indicators": ["cpu", f"only_in_{c}"]}))

    def tasks(built, out):
        cfg = {**CFG, "paths": {**CFG["paths"], "agent_tasks": tmp_path / "tasks", "views": tmp_path / out},
               "cases": {**CFG["cases"], "dataset": "ds"}, "systems": {"ds": "frontend"}}
        build_views(cfg, built)
        return {m: json.loads((view_dir(cfg, m) / "cases" / "c2" / "task.json").read_text())
                for m in ("oracle", "oncall", "exact", "widedelay")}

    assert tasks(["c2"], "alone") == tasks(cases, "all")
