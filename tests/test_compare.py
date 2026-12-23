"""How models are compared: pairing by case and resampling cases, not runs."""

import pandas as pd

from onset.eval.compare import case_means, paired, table


def runs(model, rows):
    """rows: (case, rep, svc@1, submitted)."""
    return pd.DataFrame([{"model": model, "dataset": "re2-tt", "case": c, "rep": r, "svc@1": s, "svc@3": s,
                          "ind@1": 0, "correct_backed": float(s), "submitted": sub, "calls": 5, "wall_s": 4.0,
                          "cost": 0.0} for c, r, s, sub in rows])


def test_pairs_by_case_and_keeps_nosubmits():
    a = runs("base", [("c1", 1, 0, 1), ("c2", 1, 0, 1), ("c3", 1, 0, 1)])
    b = runs("grpo", [("c1", 1, 1, 1), ("c2", 1, 0, 0)])  # c2 never submitted; c3 has no run at all
    p = paired(case_means(pd.concat([a, b])), "base", "grpo", "ac1", 1000, 0)
    assert p["n"] == 2  # c3 dropped from both sides, and n says so
    assert p["gap"] == 0.5  # the no-submit counts as wrong on c2, not dropped (which would make the gap 1.0)
    assert (p["better"], p["worse"]) == (1, 0)


def test_bootstrap_resamples_cases_not_runs(cfg):
    one = runs("m", [(f"c{i}", 1, i % 2, 1) for i in range(20)])
    three = pd.concat([one.assign(rep=r) for r in (1, 2, 3)])  # the same result three times is no new evidence
    t1, t3 = table(cfg, one), table(cfg, three)
    assert (t1.loc["m", "lo"], t1.loc["m", "hi"]) == (t3.loc["m", "lo"], t3.loc["m", "hi"])
    assert t3.loc["m", "n"] == 20
