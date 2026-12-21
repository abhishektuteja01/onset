"""GRPO reward: pays only for a backed answer, top rank dominates; its answer table holds train cases only."""

import copy

import pytest

from onset import config
from onset.eval import reward_table as T
from onset.train import reward as R

CFG = config.load()
W, EV = CFG["grpo"]["reward"], CFG["evidence"]
SERVICES = ["cartservice", "frontend", "redis", "adservice"]
ANSWER = {"service": "cartservice", "indicator": "cpu"}


def metric(name, jump):
    series = [[t, 1.0 + (0.01 * (t % 2))] for t in range(10)] + [[t, 1.0 + jump] for t in range(10, 20)]
    return ({"tool": "get_metric", "ok": True}, {"name": name, "series": series})


BACKED = [metric("cartservice_cpu", 5.0)]       # the root's own data shows the fault
UNBACKED = [metric("cartservice_cpu", 0.0)]     # looked at the root, nothing changed
PAD = [({"tool": "rank_anomalies", "ok": True}, {"ranked": []})]


@pytest.mark.parametrize("ranks, records, expected", [
    (["cartservice_mem", "redis_cpu"], BACKED, W["rank1"]),
    (["cartservice_cpu", "redis_cpu"], BACKED, W["rank1"] + W["fault"]),
    (["cartservice_cpu", "redis_cpu"], UNBACKED, 0.0),                  # a guess, however right
    (["cartservice_cpu"], [], 0.0),                                      # never looked
    (["redis_cpu", "cartservice_cpu"], BACKED, W["top3"]),
    (["redis_cpu", "frontend_cpu", "adservice_cpu", "cartservice_cpu"], BACKED, 0.0),
    ([], BACKED, 0.0),                                                    # no submit
    (["cartservice_cpu"], BACKED + PAD * (W["call_budget"] + 4), W["rank1"] + W["fault"] - 5 * W["call_cost"]),
    ([], PAD * (W["call_budget"] + 9), -9 * W["call_cost"]),               # runaway without submit is not safer
])
def test_reward_recipe(ranks, records, expected):
    assert R.reward(ranks, records, ANSWER, SERVICES, EV, W) == pytest.approx(expected)
    listing_all = R.reward(["redis_cpu"] + [f"{s}_cpu" for s in SERVICES], BACKED, ANSWER, SERVICES, EV, W)
    assert listing_all < W["rank1"]  # ranking every service never beats a backed rank 1


def test_reward_table_train_only():
    split = config.load_split(CFG)
    dev_case = split["dev"]["re2-ob"][0]
    with pytest.raises(SystemExit):
        T.build_table(CFG, {"re2-ob": [split["train"]["re2-ob"][0], dev_case]})
    bad = copy.deepcopy(CFG)
    bad["paths"]["grpo"] = CFG["paths"]["views"] / "grpo"
    with pytest.raises(SystemExit):
        T.write_table(bad)
    if not config.load()["paths"]["agent_tasks"].exists():
        pytest.skip("answers not mounted")
    table = T.build_table(CFG, {"re2-ob": split["train"]["re2-ob"][:2]})
    assert all(set(v) == set(T.TABLE_FIELDS) for v in table.values())


def test_env_tools_match_eval_specs():
    from types import SimpleNamespace

    from onset.agents.local import TOOL_SPECS
    from onset.train import grpo

    env = grpo.OnCallEnv({}, EV, W)
    methods = [getattr(env, n) for n in dir(grpo.OnCallEnv)
               if not n.startswith("_") and n not in ("reset", "get_reward")]
    trainer = SimpleNamespace(_env_tools={None: methods})
    grpo.use_eval_tool_schemas(trainer)
    assert trainer._env_tools[None] is TOOL_SPECS  # what TRL renders is exactly what eval sends to vLLM
    with pytest.raises(RuntimeError):
        grpo.use_eval_tool_schemas(SimpleNamespace(_env_tools={None: methods[:-1]}))

    class FakeToolkit:  # a tool result goes back as the eval loop's JSON string; nothing runs after the submit
        submission, calls = None, []

        def call(self, name, args):
            self.calls.append({"tool": name, "ok": True})
            if name == "submit":
                self.submission = {"ranks": args["ranks"]}
            return {"name": name, "args": args, "n": 1.5}

    env.tk = FakeToolkit()
    assert env.get_metric(name="x_cpu", pivot=None) == '{"name": "get_metric", "args": {"name": "x_cpu"}, "n": 1.5}'
    assert env.submit(ranks=["x_cpu"]) == grpo.ENDED  # the accepted submit ends the rollout, as in eval
    assert env.trace_summary() == grpo.ENDED and len(env.records) == 2

    class Base:  # TRL drops a tool reply whose suffix overruns max_completion_length, ending that rollout there
        max_completion_length, processing_class = 5, SimpleNamespace(pad_token_id=0)

        def _get_tool_suffix_ids(self, tool_messages):
            return [1, 2]
    t = grpo.end_at_submit(Base)()
    assert len(t._get_tool_suffix_ids([{"role": "tool", "content": grpo.ENDED}])) > t.max_completion_length
    assert t._get_tool_suffix_ids([{"role": "tool", "content": "{}"}]) == [1, 2]
