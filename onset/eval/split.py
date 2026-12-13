"""Build the train/dev/test split (D-012). Reads the answers only to fill (fault, service) cells.

The written file holds case ids, never answers. Load it with `onset.config.load_split`.
"""

import random

from onset.config import ROOT
from onset.eval.answers import load_answers

SPLITS = ("test", "dev", "train")


def seen_cases(cfg):
    """Case ids that already have a run: studied during the pilot, so never test cases."""
    return sorted({d.name for p in cfg["split"]["seen_runs"] for d in (ROOT / p).glob("*/re2-*") if d.is_dir()})


def build_split(cfg, seen):
    s = cfg["split"]
    rng = random.Random(s["seed"])
    out = {k: {} for k in SPLITS}
    for ds in s["in_system"]:
        cells = {}
        for cid, a in sorted(load_answers(cfg, ds).items()):
            cells.setdefault((a["fault"], a["service"]), []).append(cid)
        for k in SPLITS:
            out[k][ds] = []
        for cell, ids in sorted(cells.items()):
            if len(ids) != len(SPLITS):
                raise SystemExit(f"{ds} cell {cell} has {len(ids)} cases, expected {len(SPLITS)}")
            fresh = [c for c in ids if c not in seen]
            if not fresh:
                raise SystemExit(f"{ds} cell {cell}: every case was already seen, none can be test")
            test = rng.choice(fresh)
            rest = [c for c in ids if c != test]
            rng.shuffle(rest)
            for k, cid in zip(SPLITS, [test, *rest]):
                out[k][ds].append(cid)
    for ds in s["heldout"]:
        out["test"][ds] = sorted(load_answers(cfg, ds))
        out["dev"][ds] = out["train"][ds] = []
    for k in SPLITS:
        out[k] = {ds: sorted(ids) for ds, ids in out[k].items()}
    return {"seed": s["seed"], "seen": sorted(seen), **out}


def to_toml(split):
    ids = lambda xs: "[" + ", ".join(f'"{x}"' for x in xs) + "]"
    lines = ["# Frozen train/dev/test split (D-012). Written once by `onset split`; never edit by hand.",
             "# test: never used for training, tuning, few-shot or prompt work (CLAUDE.md rule 3).",
             f"seed = {split['seed']}", f"seen = {ids(split['seen'])}"]
    for k in SPLITS:
        lines += ["", f"[{k}]"] + [f"{ds} = {ids(v)}" for ds, v in split[k].items()]
    return "\n".join(lines) + "\n"


def batch(ids, k, n, seed):
    """Batch k of n (1-based) of a split's {dataset: [case ids]}. Each system's ids are shuffled once with
    `seed` and dealt round-robin, so the n batches cover every case exactly once and mix systems in proportion."""
    if not 1 <= k <= n:
        raise SystemExit(f"batch {k}/{n}: k must be between 1 and n")
    out = {}
    for ds, cases in ids.items():
        order = sorted(cases)
        random.Random(f"{seed}-{ds}").shuffle(order)
        out[ds] = order[k - 1::n]
    return out
