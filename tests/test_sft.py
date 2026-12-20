"""SFT export: only train cases, only good runs, in the student's loop format, with no answers in a row."""

import json

import pytest

from onset.agents import prompts
from onset.train import sft

TASK = {"case_id": "c1", "mode": "oncall", "system": "S", "alert_time": 100, "alert_text": "a",
        "data_start": 0, "data_end": 200}


def asst(mid, *blocks):
    return json.dumps({"type": "assistant", "parent_tool_use_id": None, "message": {"id": mid, "content": list(blocks)}})


def results(*pairs):
    return json.dumps({"type": "user", "message": {"content": [
        {"type": "tool_result", "tool_use_id": i, "content": [{"type": "text", "text": t}], "is_error": "error" in t}
        for i, t in pairs]}})


def use(i, name, inp):
    return {"type": "tool_use", "id": i, "name": f"mcp__rcaeval__{name}", "input": inp}


def test_sft_refuses_non_train_case():
    sft.check_train([{"case": "a"}], {"a", "b"})
    with pytest.raises(SystemExit):
        sft.check_train([{"case": "a"}, {"case": "dev-1"}], {"a", "b"})


GOOD = {"svc@1": 1, "supported": True, "stop": "submit"}


@pytest.mark.parametrize("run, turns, reason", [
    (GOOD, 5, None),
    (GOOD, 20, None),                                   # exactly the student's limit
    (GOOD, 21, "over_turns"),
    ({**GOOD, "svc@1": 0}, 5, "wrong"),
    ({**GOOD, "supported": False}, 5, "unsupported"),
    ({**GOOD, "supported": None}, 5, "unsupported"),    # no tool records: unknown is not supported
    ({**GOOD, "stop": "no_submit"}, 5, "no_submit"),
    (GOOD, None, "no_submit"),                          # graded a submit, but the stream shows none accepted
])
def test_sft_filter_keeps_correct_and_supported_only(run, turns, reason):
    assert sft.drop_reason(run, turns, max_turns=20) == reason


def test_transcript_matches_loop_format():
    r1, r2 = json.dumps({"ranked": [1]}), json.dumps({"service": "x", "rows": []})
    lines = [
        json.dumps({"type": "system", "subtype": "init"}),
        asst("m1", {"type": "thinking", "thinking": "hmm"}, {"type": "text", "text": "Ranking two ways."}),
        asst("m1", use("t1", "rank_anomalies", {"modality": "metrics"})),  # same message, next block
        results(("t1", r1)),                                              # tools run as calls arrive,
        asst("m1", use("t2", "trace_summary", {"service": "x"})),          # so results land mid-turn
        results(("t2", r2)),
        asst("m2", use("t3", "submit", {"ranks": ["bad"]})),
        results(("t3", json.dumps({"error": "unknown candidate"}))),     # rejected: the run goes on
        asst("m3", use("t4", "submit", {"ranks": ["x_cpu"]})),
        results(("t4", json.dumps({"accepted": True}))),
        asst("m4", {"type": "text", "text": "Done, x is the root."}),     # after submit: the loop never sees it
        json.dumps({"type": "result"}),
    ]
    msgs, turns, think_n, think_chars = sft.transcript(lines, TASK)
    assert msgs[:2] == [{"role": "system", "content": prompts.SYSTEM},
                        {"role": "user", "content": prompts.case_prompt(TASK)}]
    a = msgs[2]
    assert a["content"] == "Ranking two ways."
    assert [c["function"]["name"] for c in a["tool_calls"]] == ["rank_anomalies", "trace_summary"]
    assert json.loads(a["tool_calls"][0]["function"]["arguments"]) == {"modality": "metrics"}
    assert msgs[3:5] == [{"role": "tool", "tool_call_id": "t1", "content": r1},
                         {"role": "tool", "tool_call_id": "t2", "content": r2}]
    assert msgs[5]["tool_calls"][0]["id"] == "t3" and msgs[-1]["tool_calls"][0]["id"] == "t4"
    assert [m["role"] for m in msgs] == ["system", "user", "assistant", "tool", "tool", "assistant", "tool", "assistant"]
    assert turns == 3 and (think_n, think_chars) == (1, 3)
    assert "hmm" not in json.dumps(msgs) and "Done" not in json.dumps(msgs)


def test_transcript_without_accepted_submit_has_no_turns():
    lines = [asst("m1", use("t1", "submit", {"ranks": ["bad"]})), results(("t1", json.dumps({"error": "no"})))]
    assert sft.transcript(lines, TASK)[1] is None


def test_sft_rows_carry_no_answer_fields():
    run = {"case": "c1", "dataset": "re2-ob", "seed": 0, "mode": "oncall", "model": "haiku", "rep": 1,
           "fault": "cpu", "svc@1": 1, "svc@3": 1, "ind@1": 0, "supported": True, "looked": True,
           "split": "train", "dir": "/x", "page": "rule"}
    row = sft.sft_row(run, [], 3)
    assert set(row) == {*sft.META, "turns", "messages"}
