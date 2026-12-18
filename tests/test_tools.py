"""Tool outputs on a tiny synthetic case: the metric ranker, the trace change score, and no fault start."""

import json

import numpy as np
import pandas as pd
import pytest
from RCAEval.agent.toolkit import CaseToolkit

from onset.tools.toolkit import OnCallToolkit

START, PIVOT, END = 1_700_000_000, 1_700_000_480, 1_700_000_600


def make_case(path, inject_time=False):
    t = np.arange(START, END)
    bursty = np.where((t - START) % 60 < 3, 500.0, 0.0)       # near zero, bursts every minute, before and after
    smooth = 100 + 0.5 * np.sin(t / 7.0) + 50.0 * (t >= PIVOT)  # small wiggle, steps up at the pivot
    pd.DataFrame({"time": t, "redis_diskio": bursty, "cartservice_cpu": smooth}).to_csv(path / "metrics.csv", index=False)
    spans = [(s, 3900 if s < PIVOT else 204000) for s in range(START, END, 2)] + \
            [(s + 1, 300000) for s in range(START, END, 10)]  # a slow tail keeps p90 flat while p50 jumps
    pd.DataFrame({"startTime": [s * 1_000_000 for s, _ in spans], "serviceName": "cartservice",
                  "operationName": "GetCart", "spanID": range(len(spans)), "parentSpanID": "",
                  "duration": [d for _, d in spans], "statusCode": 0}).to_csv(path / "traces.csv", index=False)
    task = {"case_id": "x", "dataset": "re2-ob", "files": {"metrics": "metrics.csv", "traces": "traces.csv"},
            "candidate_services": ["cartservice", "redis"], "mode": "oncall", "pivot_time": PIVOT,
            "alert_time": PIVOT, "alert_text": "alert", "data_start": START, "data_end": END}
    if inject_time:
        task["inject_time"] = PIVOT - 200
    (path / "task.json").write_text(json.dumps(task))
    return OnCallToolkit(path)


@pytest.fixture
def tk(tmp_path):
    return make_case(tmp_path)


def test_rank_bursty_series_below_a_step(tk):
    """A series that bursts in normal times outranked slow faults under plain BARO."""
    names = [r["name"] for r in tk.call("rank_anomalies", {"modality": "metrics"})["ranked"]]
    assert names.index("cartservice_cpu") < names.index("redis_diskio")
    baro = [r["name"] for r in CaseToolkit.rank_anomalies(tk, "metrics")["ranked"]]
    assert baro.index("redis_diskio") < baro.index("cartservice_cpu")  # the bug this guards against


def keys(x):
    if isinstance(x, dict):
        return set(x) | set().union(*map(keys, x.values()))
    if isinstance(x, list):
        return set().union(*map(keys, x)) if x else set()
    return set()


def test_tools_read_no_fault_start(tmp_path):
    a, b = tmp_path / "a", tmp_path / "b"
    a.mkdir(), b.mkdir()
    plain, leaky = make_case(a), make_case(b, inject_time=True)
    for name, args in (("rank_anomalies", {"modality": "metrics"}), ("get_metric", {"name": "cartservice_cpu"}),
                       ("trace_summary", {})):
        out = plain.call(name, args)
        assert out == leaky.call(name, args) and "error" not in out
        assert not any("inject" in k for k in keys(out))


def test_trace_change_sees_a_p50_jump(tk):
    row = tk.call("trace_summary", {})["rows"][0]
    assert row["before"]["p50_ms"] == 3.9 and row["after"]["p50_ms"] == 204.0
    assert row["after"]["p90_ms"] == row["before"]["p90_ms"]
    assert row["change"] > 10
