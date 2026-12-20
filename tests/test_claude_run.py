"""Claude runs: an infra failure is retried on resume, never scored as a wrong answer."""

import json
from types import SimpleNamespace as NS

import pytest

from onset.agents import claude

OK = json.dumps({"type": "result", "is_error": False, "usage": {}})


@pytest.mark.parametrize("code, stdout, submits, final, stop", [
    (1, "", False, False, "exit_1"),                       # crash, no answer: retry
    (0, "not json", False, False, "bad_output"),           # clean exit, broken output: retry
    (0, json.dumps({"type": "result", "is_error": True}), False, False, "bad_output"),
    (0, json.dumps({"type": "assistant"}), False, False, "bad_output"),  # stream cut before its result line
    (0, OK, False, True, "no_submit"),                     # the model gave no answer: final
    (1, "", True, True, "exit_1"),                         # answered, then crashed: keep the answer
])
def test_failed_run_is_retried(tmp_path, monkeypatch, code, stdout, submits, final, stop):
    case = tmp_path / "views" / "c1"
    case.mkdir(parents=True)
    (case / "task.json").write_text("{}")
    out, runs = tmp_path / "runs", []

    def fake_run(cmd, **kw):
        runs.append(cmd)
        if submits:
            (out / "c1" / "submission.json").write_text(json.dumps({"ranks": ["a_cpu"], "reasoning": None}))
        return NS(returncode=code, stdout=stdout, stderr="boom")

    monkeypatch.setattr(claude, "full_prompt", lambda task: "p")
    monkeypatch.setattr(claude.subprocess, "run", fake_run)
    p = claude.run_case("oncall", "m", case, out, timeout=5)
    rec = out / "c1"
    assert p["stop"] == stop
    assert (rec / "prediction.json").exists() == final
    assert (rec / "failed.json").exists() != final
    if submits:
        assert json.loads((rec / "prediction.json").read_text())["ranks"] == ["a_cpu"]
    claude.run_case("oncall", "m", case, out, timeout=5)  # resume: only a failed run runs again
    assert len(runs) == (1 if final else 2)
