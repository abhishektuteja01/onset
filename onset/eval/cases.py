"""Pick which cases go into a view. Reads the answers only to spread cases over faults and services."""

import random

from onset.eval.answers import load_answers


def pick_cases(cfg):
    """n cases spread over fault types and services, the same on every run for a given seed."""
    n, seed = cfg["cases"]["n"], cfg["cases"]["seed"]
    answers = list(load_answers(cfg).values())
    rng = random.Random(seed)
    by_fault = {}
    for a in answers:
        by_fault.setdefault(a["fault"], []).append(a)
    picked, faults = [], sorted(by_fault)
    for lst in by_fault.values():
        rng.shuffle(lst)
    i = 0
    while len(picked) < n:
        lst = by_fault[faults[i % len(faults)]]
        seen = {p["service"] for p in picked if p["fault"] == lst[0]["fault"]}
        nxt = (next((a for a in lst if a["service"] not in seen and a not in picked), None)
               or next(a for a in lst if a not in picked))
        picked.append(nxt)
        i += 1
    return sorted(p["case_id"] for p in picked)
