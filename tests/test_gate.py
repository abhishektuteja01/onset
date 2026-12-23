"""The CI gate itself: a gate that passes everything looks exactly like a healthy one."""

import json
import shutil

import pytest

from onset.agents import prompts
from onset.eval import gate
from onset.tools.toolkit import OnCallToolkit


def rewrite_tasks(c, change):
    for d in gate.cases(c, "oncall"):
        t = json.loads((d / "task.json").read_text())
        t.update(change)
        (d / "task.json").write_text(json.dumps(t))


@pytest.mark.parametrize("change, says", [
    ({"inject_time": gate.INJECT}, "has inject_time"),
    ({"data_start": gate.INJECT - 300, "data_end": gate.INJECT + 300}, "same spot"),   # a window centred on the fault
    ({"alert_text": f"fault began at {gate.INJECT}"}, "shows the fault start"),
])
def test_gate_catches_planted_leak(tmp_path, cfg, change, says):
    c = gate.build_fake(cfg, tmp_path)
    assert gate.check_leaks(c) == []
    rewrite_tasks(c, change)
    assert any(says in p for p in gate.check_leaks(c))


@pytest.fixture
def folder(tmp_path, cfg):
    return shutil.copytree(cfg["paths"]["replay"], tmp_path / "replay")


def test_gate_fails_on_any_grade_change(folder, cfg):
    # One run up and one down: the average is the same, so a gate on the score alone would pass.
    grades = json.loads((folder / gate.GRADES).read_text())
    right = next(k for k, g in grades.items() if g["svc@1"] == 1)
    wrong = next(k for k, g in grades.items() if g["svc@1"] == 0)
    grades[right]["svc@1"], grades[wrong]["svc@1"] = 0, 1
    gate.dump(folder / gate.GRADES, grades)
    assert len(gate.run(cfg, folder)["replay"]) == 2


def test_exam_change_needs_new_baselines(folder, cfg, monkeypatch):
    # Saved runs cannot react to a new prompt or tool result, so replay stays green; the exam check must not.
    with monkeypatch.context() as m:
        m.setattr(prompts, "SYSTEM", prompts.SYSTEM + " Be quick.")
        found = gate.run(cfg, folder)
        assert found["exam"] and not found["replay"]
    old = OnCallToolkit.trace_summary
    monkeypatch.setattr(OnCallToolkit, "trace_summary", lambda self, **k: {**old(self, **k), "n_operations": 99})
    assert gate.run(cfg, folder)["exam"]
