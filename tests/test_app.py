"""The on-call app graph (step 14): evidence from tool results, honest agreement, and the extra-runs branch."""

import json

import pytest
from langgraph.checkpoint.memory import InMemorySaver

from onset import app

SERVICES = ["cartservice", "currencyservice", "frontend"]


def metric(seq, name, before, after):
    call = {"seq": seq, "tool": "get_metric", "args": {"name": name}, "ok": True}
    return call, {"name": name, "series": [[1000 + 15 * i, before if i < 10 else after] for i in range(20)]}


def run(top, records=()):
    return {"ranks": [top] if top else [], "records": list(records), "stop": "submit" if top else "no_submit",
            "usage": {}}


def invoke(tmp_path, cfg, script):
    """Run the graph on a fake case; script[k-1] is run k's result. Returns (final state, run numbers asked for)."""
    tmp_path.mkdir(exist_ok=True)
    (tmp_path / "task.json").write_text(json.dumps({"case_id": "c1", "alert_text": "[FIRING] frontend p90 latency",
                                                    "candidate_services": SERVICES}))
    asked = []

    def runner(case_dir, k):
        asked.append(k)
        return script[k - 1]

    g = app.build(runner, cfg["app"], cfg["evidence"], {}, InMemorySaver())
    conf = {"configurable": {"thread_id": "t"}}
    g.invoke({"case_dir": str(tmp_path)}, conf)
    return g.get_state(conf).values, sorted(asked)


def test_note_evidence_comes_from_tool_results(tmp_path, cfg):
    # The pick's own metric jumps 10 -> 50; another service's metric jumps too. The note must show only the
    # pick's data, with numbers computed from the returned series (not the model's text, not other services).
    recs = [metric(1, "currencyservice_cpu", 10.0, 50.0), metric(2, "cartservice_mem", 1.0, 90.0)]
    state, _ = invoke(tmp_path, cfg, [run("currencyservice_cpu", recs)] * 3)
    ev = state["note"]["evidence"]
    assert [e["name"] for e in ev] == ["currencyservice_cpu"]
    assert (ev[0]["before"], ev[0]["after"], ev[0]["at"]) == (10.0, 50.0, 1150)
    assert "cartservice" not in app.render(state["note"])


def test_confidence_counts_nosubmits_as_disagreement(cfg):
    # One answer and two runs that never submitted is not "all agree": dropping the no-submits would say 1/1.
    c = app.consensus([run("currencyservice_cpu", [metric(1, "currencyservice_cpu", 10.0, 50.0)]), run(None), run(None)],
                      SERVICES, cfg["evidence"])
    assert (c["pick"], c["agree"], c["total"], c["bucket"]) == ("currencyservice", 1, 3, "split")


def test_disagreement_routes_to_more_runs(tmp_path, cfg):
    s = cfg["app"]
    backed = [metric(1, "currencyservice_cpu", 10.0, 50.0)]
    agree = [run("currencyservice_cpu", backed)] * s["runs"]
    _, asked = invoke(tmp_path / "a", cfg, agree)
    assert asked == list(range(1, s["runs"] + 1))   # all agree and backed: no extra runs

    total = s["runs"] + s["extra_runs"] * s["max_extra_rounds"]
    split = [run("currencyservice_cpu", backed), run("cartservice_cpu")] * total
    state, asked = invoke(tmp_path / "b", cfg, split)
    assert asked == list(range(1, total + 1))   # split vote: extra runs, then stops
    assert state["consensus"]["total"] == total


def test_dead_server(tmp_path, cfg):
    # A run the server never answered is not a vote for "unknown": the thread stops, then resumes with only that run.
    with pytest.raises(app.RunFailed):
        app._run_result({"failed": True, "stop": "error: ConnectionError"}, tmp_path)
    (tmp_path / "task.json").write_text(json.dumps({"case_id": "c1", "alert_text": "page", "candidate_services": SERVICES}))
    down, asked = {2}, []

    def runner(case_dir, k):
        asked.append(k)
        if k in down:
            raise app.RunFailed("error: ConnectionError")
        return run("currencyservice_cpu", [metric(1, "currencyservice_cpu", 10.0, 50.0)])

    g, conf = app.build(runner, cfg["app"], cfg["evidence"], {}, InMemorySaver()), {"configurable": {"thread_id": "t"}}
    with pytest.raises(app.RunFailed):
        g.invoke({"case_dir": str(tmp_path)}, conf)
    assert "note" not in g.get_state(conf).values
    down.clear()
    g.invoke(None, conf)
    assert g.get_state(conf).values["note"]["agreement"] == "3 of 3 runs"
    assert asked.count(2) == 2
