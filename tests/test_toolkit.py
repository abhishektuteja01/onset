"""The movable pivot and the case overview."""

import pytest

from conftest import needs
from onset import config
from onset.env.views import view_dir
from onset.tools.toolkit import OnCallToolkit

CASES = view_dir(config.load(), "oncall") / "cases"
pytestmark = needs(CASES)


@pytest.fixture(scope="module")
def tk():
    return OnCallToolkit(next(iter(sorted(CASES.iterdir()))))


def test_pivot_outside_the_window_is_rejected(tk):
    r = tk.call("get_metric", {"name": "frontend_cpu", "pivot": tk.window["start"] - 60})
    assert "pivot must be inside the telemetry window" in r["error"]


def test_pivot_moves_the_split_then_resets(tk):
    mid = (tk.window["start"] + tk.default_pivot) // 2
    moved = tk.call("get_metric", {"name": "frontend_cpu", "pivot": mid})
    default = tk.call("get_metric", {"name": "frontend_cpu"})
    assert moved["before_inject"] != default["before_inject"]
    assert tk.inject_time == tk.default_pivot


def test_describe_case_hides_the_fault_start(tk):
    d = tk.call("describe_case")
    assert "inject_time" not in d and "standard_window" not in d and "fault_start_time" not in d
