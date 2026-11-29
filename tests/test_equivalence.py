"""The package reproduces the phase 0 pilot exactly: same tool results, same BARO ranks, same scores.

These read local data (views/, runs/), so they skip on a fresh clone.
"""

import json
from functools import cache

import pandas as pd
import pytest

from conftest import needs
from onset import config
from onset.agents.baro import run_baro
from onset.env.views import view_dir
from onset.eval.score import score_runs
from onset.tools.toolkit import OnCallToolkit

CFG = config.load()
RUNS = CFG["paths"]["runs"]
CLAUDE_RUNS = sorted(RUNS.glob("*/*/results.jsonl")) if RUNS.exists() else []
pytestmark = needs(CFG["paths"]["views"])


@cache
def shared_cache(case_dir):
    return {}  # raw files load once per case, shared across replays


def toolkit(mode, case):
    case_dir = view_dir(CFG, mode) / "cases" / case
    tk = OnCallToolkit(case_dir)
    tk._cache = shared_cache(str(case_dir))
    return tk


@pytest.mark.parametrize("results", CLAUDE_RUNS, ids=lambda p: f"{p.parent.parent.name}/{p.parent.name}")
def test_replayed_tool_calls_match_saved_results(results):
    """Every tool call a pilot agent made returns the same result today."""
    run = results.parent
    mode = run.parent.name.split("-", 1)[0]
    calls = [json.loads(l) for l in open(run / "calls.jsonl")]
    saved = [json.loads(l) for l in open(results)]
    tk = toolkit(mode, run.name)
    for c, s in zip(calls, saved, strict=True):
        got = json.loads(json.dumps(tk.call(c["tool"], c["args"]), default=str))
        assert got == s["result"], f"call {c['seq']} {c['tool']}({c['args']})"


@pytest.mark.parametrize("mode", ["oracle", "oncall"])
def test_baro_ranks_match_pilot(mode):
    saved = [json.loads(l) for l in open(RUNS / f"{mode}-baro" / "preds.jsonl")]
    for s in saved:
        got = run_baro(mode, view_dir(CFG, mode) / "cases" / s["case_id"], CFG["baro"]["top_k"])
        assert got["ranks"] == s["ranks"], s["case_id"]


def test_rescore_matches_saved_scores():
    saved = pd.read_csv(RUNS / "scores.csv")
    got = score_runs(CFG)
    pd.testing.assert_frame_equal(got.reset_index(drop=True), saved, check_dtype=False)
