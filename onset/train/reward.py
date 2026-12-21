"""GRPO reward (step 12). The train-only table it grades against is built by onset/eval/reward_table.py.

The reward grades a rollout the way eval does: score_one for the ranking, evidence check v1 (D-013) for
support. Service credit needs the root's own data to show the fault (hard gate), so a lucky guess earns
nothing. Weights live in [grpo.reward].
"""

from onset.eval.evidence import check
from onset.eval.score import score_one


def reward(ranks, records, answer, services, ev, w):
    """One rollout's reward. ranks: the accepted submit's list ([] if none); records: [(call, result)]."""
    credit = 0.0
    if ranks:
        s = score_one({"ranks": ranks}, answer, services)
        credit = w["rank1"] if s["svc@1"] else (w["top3"] if s["svc@3"] else 0.0)
        if credit and not check(records, answer["service"], services, ev)["supported"]:
            credit = 0.0  # correct but not backed by the root's own data: a guess
        if credit and s["ind@1"]:
            credit += w["fault"]
    calls = sum(1 for c, _ in records if c["tool"] != "submit")
    return credit - w["call_cost"] * max(0, calls - w["call_budget"])  # applies with or without a submit
