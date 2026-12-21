"""The GRPO reward table: case -> root service and indicator, for train cases only (step 12).

Rule 1: only eval code reads answers. Built on the laptop, it holds just what onset/train/reward.py grades
with and goes to runs/grpo/, never under views/, which is all the agent's tools can read. Rule 3: it refuses
any case outside the train split.
"""

import json

from onset import config
from onset.eval.answers import load_answers

TRAIN = "train"
TABLE_FIELDS = ("service", "indicator")  # all a reward needs; nothing else leaves the laptop


def build_table(cfg, case_ids_by_dataset):
    """{case_id: {"service", "indicator"}} for train cases only; refuses any other case (rule 3)."""
    train = config.load_split(cfg)[TRAIN]
    table = {}
    for ds, ids in case_ids_by_dataset.items():
        bad = sorted(set(ids) - set(train.get(ds, [])))
        if bad:
            raise SystemExit(f"refusing reward table: {len(bad)} case(s) not in the train split, e.g. {bad[:3]}")
        answers = load_answers(cfg, ds)
        table.update({c: {k: answers[c][k] for k in TABLE_FIELDS} for c in ids})
    return table


def write_table(cfg):
    """runs/grpo/reward_table.json for every train case."""
    out, views = cfg["paths"]["grpo"], cfg["paths"]["views"]
    if out == views or views in out.parents:
        raise SystemExit(f"refusing to write answers under views/: {out}")
    table = build_table(cfg, config.load_split(cfg)[TRAIN])
    out.mkdir(parents=True, exist_ok=True)
    (out / "reward_table.json").write_text(json.dumps(table, indent=1, sort_keys=True))
    return out / "reward_table.json", len(table)
