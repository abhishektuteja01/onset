"""Tracing watches the app: it must not change what the model gets, hold up a note, or count work twice."""

import copy
import json
from types import SimpleNamespace as NS

import litellm
import pytest

from onset import cli, trace
from onset.agents import local
from onset.env.fake import build_fake
from onset.env.views import view_dir

MODEL = "qwen35-9b-grpo"
TURNS = [("describe_case", {}), ("get_metric", {"name": "cartservice_cpu"}), ("submit", {"ranks": ["cartservice_cpu"]})]


@pytest.fixture
def fake(tmp_path, cfg, monkeypatch):
    """A fake case, a fake model that answers it in three turns, and every request it got."""
    c = build_fake(cfg, tmp_path)
    c["paths"]["app"] = tmp_path / "app"
    requests = []

    def completion(**kw):
        requests.append(copy.deepcopy(kw))
        name, args = TURNS[sum(m["role"] == "assistant" for m in kw["messages"])]
        call = NS(id="t", function=NS(name=name, arguments=json.dumps(args)))
        return NS(usage=NS(prompt_tokens=10, completion_tokens=2), choices=[NS(message=NS(content="", tool_calls=[call]))])

    monkeypatch.setattr(litellm, "completion", completion)
    monkeypatch.setattr(trace, "target", lambda: None)
    return NS(cfg=c, case=view_dir(c, "oncall") / "cases" / "fake-1", requests=requests)


def run_app(fake, **kw):
    cli.cmd_app(fake.cfg, NS(**{"case": str(fake.case), "model": MODEL, "api_base": None, "thread": "t", "yes": True, **kw}))
    return fake.cfg["paths"]["app"] / "t"


def spans(folder):
    return [s for line in (folder / trace.FILE).read_text().splitlines()
            for rs in json.loads(line)["resourceSpans"] for ss in rs["scopeSpans"] for s in ss["spans"]]


def test_tracing_does_not_change_model_requests(tmp_path, fake):
    # The step 13 score holds only for the requests it was measured on.
    lcfg, tracer = fake.cfg["local"], trace.Tracer(tmp_path, "t", MODEL)
    plain = local.run_case("oncall", fake.case, tmp_path / "off", lcfg, MODEL)
    off = fake.requests[:]
    fake.requests.clear()
    traced = local.run_case("oncall", fake.case, tmp_path / "on", lcfg, MODEL,
                            lambda c, k: (tracer.completion(c, MODEL, 1.0), tracer.toolkit(k)))
    assert len(off) == len(TURNS) and fake.requests == off
    assert traced["ranks"] == plain["ranks"] and len(spans(tmp_path)) == 2 * len(TURNS)


def test_trace_failure_never_blocks_the_note(fake, monkeypatch, capsys):
    monkeypatch.setattr(trace, "target", lambda: ("http://127.0.0.1:9/v1/traces", {}))   # nothing listens there
    monkeypatch.setattr(trace._File, "export", lambda *a: 1 / 0)                         # and the disk write fails
    assert (run_app(fake) / "note.md").exists()
    assert "trace not sent" in capsys.readouterr().out


def test_resumed_thread_stays_one_trace(fake, monkeypatch):
    real, calls = local.run_case, []

    def dies_on_run_3(mode, case_dir, rec, *a, **kw):
        calls.append(rec.parent.name)
        if rec.parent.name == "r3" and calls.count("r3") == 1:
            raise KeyboardInterrupt
        return real(mode, case_dir, rec, *a, **kw)

    monkeypatch.setattr(local, "run_case", dies_on_run_3)
    with pytest.raises(KeyboardInterrupt):
        run_app(fake)
    folder = run_app(fake)
    note, found = json.loads((folder / "note.json").read_text()), spans(folder)
    assert [r["k"] for r in note["runs"]] == [1, 2, 3]
    assert len({s["traceId"] for s in found}) == 1
    # three runs of three model calls each: the runs finished before the stop are not repeated
    assert sum(s["name"] == "model call" for s in found) == 3 * len(TURNS) == len(fake.requests)
    assert [s["name"] for s in found if "parentSpanId" not in s] == ["onset app"] * 2
    ids = {s["spanId"] for s in found}
    assert all(s.get("parentSpanId", s["spanId"]) in ids for s in found)
