"""The movable pivot: only inside the window, and always reset after a call."""

import pytest

from conftest import needs
from onset import config
from onset.env.views import view_dir
from onset.tools.toolkit import OnCallToolkit

CFG = config.load()
CASES = view_dir(CFG, "oncall") / "cases"
pytestmark = needs(CASES)


@pytest.fixture(scope="module")
def tk():
    return OnCallToolkit(next(iter(sorted(CASES.iterdir()))))


@pytest.mark.parametrize("where", ["start", "end", "before", "after"])
def test_pivot_on_or_outside_the_window_is_rejected(tk, where):
    w = tk.window
    pivot = {"start": w["start"], "end": w["end"], "before": w["start"] - 60, "after": w["end"] + 60}[where]
    r = tk.call("get_metric", {"name": "frontend_cpu", "pivot": pivot})
    assert "pivot must be inside the telemetry window" in r["error"]
    assert tk.calls[-1]["ok"] is False


def test_pivot_moves_the_split_then_resets(tk):
    mid = (tk.window["start"] + tk.default_pivot) // 2
    moved = tk.call("get_metric", {"name": "frontend_cpu", "pivot": mid})
    default = tk.call("get_metric", {"name": "frontend_cpu"})
    assert moved["before_inject"] != default["before_inject"]
    assert tk.inject_time == tk.default_pivot
    assert tk.calls[-2]["args"]["pivot"] == mid


def test_describe_case_hides_the_fault_start(tk):
    d = tk.call("describe_case")
    assert "inject_time" not in d and "standard_window" not in d and "fault_start_time" not in d
    assert d["alert"]["fired_at"] == tk.task["alert_time"]
