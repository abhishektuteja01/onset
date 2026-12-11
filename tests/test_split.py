"""The frozen train/dev/test split (D-012): no case in two splits, studied cases never test, never reshuffled."""

from collections import Counter

from conftest import needs
from onset import config
from onset.eval.cases import pick_cases
from onset.eval.split import build_split, to_toml

CFG = config.load()
SPLIT = config.load_split(CFG)
TASKS = CFG["paths"]["agent_tasks"]
SYSTEMS = CFG["split"]["in_system"] + CFG["split"]["heldout"]


@needs(TASKS)
def test_split_disjoint_and_complete():
    placed = Counter(c for k in ("test", "dev", "train") for ids in SPLIT[k].values() for c in ids)
    exported = {d.name for ds in SYSTEMS for d in (TASKS / ds / "cases").iterdir()}
    assert [c for c, n in placed.items() if n > 1] == []
    assert set(placed) == exported


@needs(TASKS)
def test_pilot_cases_not_in_test():
    test = {c for ids in SPLIT["test"].values() for c in ids}
    assert not set(pick_cases(CFG)) & test  # the 20 cases every pilot and step 3 run used


@needs(TASKS)
def test_split_frozen():
    assert to_toml(build_split(CFG, SPLIT["seen"])) == CFG["paths"]["split"].read_text()
