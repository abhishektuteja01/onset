"""Four small fake incidents, built by the real view code: the CI gate's test set and the MCP server's demo cases."""

import json

import numpy as np
import pandas as pd

from onset.env.views import build_views

# cartservice's CPU steps up at INJECT, and the frontend slows down a little later

T0, INJECT, END = 1_708_474_000, 1_708_474_720, 1_708_475_440   # 24 min, the fault in the middle, like RCAEval
FAKE = ("fake-1", "fake-2", "fake-3", "fake-4")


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
