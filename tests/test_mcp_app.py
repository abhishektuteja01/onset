"""The installable MCP server: what it lets a chat open, and that one incident never mixes with the next."""

import json

import pytest

from onset import config
from onset.env.fake import FAKE
from onset.tools.mcp_app import Session


@pytest.fixture
def empty(tmp_path, cfg):
    """Settings on a machine with no data: no views, and runs in a temp folder."""
    return {**cfg, "paths": {**cfg["paths"], "views": tmp_path / "views", "agent_tasks": tmp_path / "tasks",
                             "mcp": tmp_path / "mcp"}}


def add_view(cfg, split, view, case_id, source):
    d = cfg["paths"]["views"] / split / view / "cases" / case_id
    d.mkdir(parents=True)
    (d / "task.json").write_text((source / "task.json").read_text())


def test_mcp_opens_only_dev_oncall_cases(tmp_path, empty):
    s, split = Session(empty, tmp_path / "demo"), config.load_split(empty)
    dev, dev2, test = split["dev"]["re2-ob"][0], split["dev"]["re2-ob"][1], split["test"]["re2-ob"][0]
    fake = s.demo["fake-1"]
    add_view(empty, "dev", "oncall-re2-ob", dev, fake)
    add_view(empty, "dev", "oracle-re2-ob", dev2, fake)     # gives the fault start
    add_view(empty, "dev", "oncall-re2-ob", test, fake)     # a test case in the wrong folder
    add_view(empty, "test", "oncall-re2-ob", test, fake)
    assert set(s.cases()) == {*FAKE, dev}
    assert "error" not in s.call("open_case", {"case_id": dev})
    for bad in (dev2, test, f"../../oracle-re2-ob/cases/{dev2}", "../../agent_tasks", str(fake), "", None):
        assert "error" in s.call("open_case", {"case_id": bad}), bad
    assert s.toolkit.case_dir.endswith(dev)   # a refused open leaves the open case alone


def test_mcp_new_case_starts_clean(tmp_path, empty):
    s = Session(empty, tmp_path / "demo")
    s.call("open_case", {"case_id": "fake-1"})
    s.call("get_metric", {"name": "cartservice_cpu"})
    assert s.call("submit", {"ranks": ["cartservice_cpu"]})["evidence_check"]["status"].startswith("supported")
    first, saved = s.folder, (s.folder / "calls.jsonl").read_text()

    s.call("open_case", {"case_id": "fake-2"})
    assert s.toolkit.submission is None and s.folder != first
    assert s.call("describe_case", {})["case_id"] == "fake-2"
    # fake-1's look at cartservice must not back the answer to fake-2
    assert "never looked" in s.call("submit", {"ranks": ["cartservice_cpu"]})["evidence_check"]["status"]
    assert (first / "calls.jsonl").read_text() == saved
    assert [json.loads(x)["tool"] for x in (s.folder / "calls.jsonl").read_text().splitlines()] == ["describe_case", "submit"]


def test_mcp_demo_works_without_data(tmp_path, empty):
    """Through the real server process: a stray print to stdout, or a need for views/, breaks only a newcomer's install."""
    import sys

    import anyio
    from mcp import ClientSession, StdioServerParameters
    from mcp.client.stdio import stdio_client

    text = empty["source"].read_text()
    for key in ("views", "agent_tasks", "mcp"):
        old = next(l for l in text.splitlines() if l.startswith(f"{key} = "))
        text = text.replace(old, f'{key} = "{empty["paths"][key]}"')
    (tmp_path / "c.toml").write_text(text)
    params = StdioServerParameters(command=sys.executable, cwd=str(tmp_path),
                                   args=["-m", "onset.cli", "--config", str(tmp_path / "c.toml"), "mcp"])

    async def main():
        async with stdio_client(params) as (r, w), ClientSession(r, w) as c:
            await c.initialize()
            call = lambda tool, /, **a: c.call_tool(tool, a)
            get = lambda res: json.loads(res.content[0].text)
            assert get(await call("list_cases"))["demo"] == list(FAKE)
            assert "error" in get(await call("describe_case"))   # nothing open yet
            assert "alert fired" in get(await call("open_case", case_id="fake-1"))["page"]
            await call("get_metric", name="cartservice_cpu")
            return get(await call("submit", ranks=["cartservice_cpu"]))

    out = anyio.run(main)["evidence_check"]
    assert out["status"].startswith("supported") and out["evidence"][0].startswith("cartservice_cpu")
    assert not empty["paths"]["views"].exists()


@pytest.mark.parametrize("pivot", ["alert", "", "nan", "1e999", [1], {}])
def test_bad_pivot(tmp_path, empty, pivot):
    # A model's bad argument is its own mistake: it gets an error back and goes on. Raising would lose the whole run.
    s = Session(empty, tmp_path / "demo")
    s.call("open_case", {"case_id": "fake-1"})
    assert "pivot must be inside" in s.call("rank_anomalies", {"modality": "metrics", "pivot": pivot})["error"]
    assert s.toolkit.calls[-1]["ok"] is False
    assert "error" not in s.call("get_metric", {"name": "cartservice_cpu"})


def test_slow_log_pattern(tmp_path, empty):
    # (\w+\s?)+$ backtracks for hours on one long line, and the chat's server would hang with it.
    s = Session(empty, tmp_path / "demo")
    s.call("open_case", {"case_id": "fake-1"})
    assert "repeats a repeat" in s.call("search_logs", {"pattern": r"(\w+\s?)+$"})["error"]
    assert s.call("search_logs", {"pattern": r"timeout after \d+ ms|refused.*"})["matches"] > 0
