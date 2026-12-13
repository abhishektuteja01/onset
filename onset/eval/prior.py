"""The no-telemetry prior (D-007): guess the root cause from the train split's answers alone, no telemetry.

It shows how much the "only 5 services get faulted" pattern gives away. It reads answers, so it lives in
eval code and writes only under runs/ (rule 1). Only train answers count (rule 3).
"""

import json
import random
from collections import Counter

from onset.eval.answers import load_answers


def prior_ranks(answers, train_ids, services, seed):
    """Ranks for every case of one system: the train split's most frequent "service_indicator" answers first,
    then the remaining candidate services. Ties and the rest go in a seeded random order (seed it per case),
    so a system with no train cases (Train Ticket) gets a uniform guess."""
    rng = random.Random(seed)
    counts = Counter(f"{answers[c]['service']}_{answers[c]['indicator']}" for c in train_ids)
    names = sorted(counts)
    rng.shuffle(names)
    ranked = sorted(names, key=lambda n: -counts[n])  # stable: shuffled order breaks ties
    named = {n.rsplit("_", 1)[0] for n in ranked}
    rest = sorted(s for s in services if s not in named)
    rng.shuffle(rest)
    return ranked + rest


def write_prior(sc, train_ids, case_ids, mode, services):
    """runs/<split>/<ds>/<mode>-prior/preds.jsonl. Each case draws its own order, so a lucky shared draw
    can't stand for the pattern when answers cluster (TT: 5 services, 18 cases each)."""
    answers = load_answers(sc, sc["cases"]["dataset"])
    out = sc["paths"]["runs"] / f"{mode}-prior"
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "preds.jsonl", "w") as f:
        for c in case_ids:
            ranks = prior_ranks(answers, train_ids, services, f"{sc['cases']['seed']}-{c}")
            f.write(json.dumps({"case_id": c, "mode": mode, "model": "prior", "ranks": ranks,
                                "stop": "submit", "usage": {}}) + "\n")
    return out
