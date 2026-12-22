"""GRPO from the SFT adapter (step 12, D-009). Runs on a GPU node: `onset grpo-train`.

TRL's GRPOTrainer drives the rollouts through `environment_factory`: OnCallEnv exposes one method per agent
tool over OnCallToolkit and owns the reward (onset/train/reward.py). Two things keep training identical to
eval, where it matters:
  - the prompt: the tool schemas TRL renders are set to TOOL_SPECS exactly (TRL would otherwise derive them
    from the methods' docstrings), and tool results go back as the same JSON string the eval loop sends;
  - the model: vLLM runs text only with the Triton prefill backend, as `serve_args` does for eval.
  - the end: the eval loop stops at the accepted submit. TRL's loop runs while the model calls tools, so the
    accepted submit replies with ENDED, and EndAtSubmit makes TRL drop that reply and end the rollout there.
Kept different, on purpose: TRL's loop has no forced submit at the turn limit; a run with no submit earns 0.
Rollouts sample with eval's temperature/top_p/top_k but no presence penalty: vLLM's returned logprobs include
penalties and the trainer's do not, so a penalty makes every rollout look off-policy to the IS correction.

Settings in [grpo]; the reward table (train cases only) is built on the laptop by onset/eval/reward_table.py.
"""

import json
from pathlib import Path

from onset import config
from onset.agents import prompts
from onset.agents.local import TOOL_SPECS
from onset.env.views import view_dir
from onset.tools.toolkit import OnCallToolkit
from onset.train.reward import reward

TOOL_NAMES = [t["function"]["name"] for t in TOOL_SPECS]
ENDED = json.dumps({"error": "the investigation ended with the accepted submit"})  # never reaches the model


class OnCallEnv:
    """One rollout's tools over one case view. reset() picks the case; get_reward() grades the finished run."""

    def __init__(self, table, ev, weights):
        self.table, self.ev, self.weights = table, ev, weights
        self.tk, self.case, self.records = None, None, []

    def reset(self, case_dir, case, **_):
        self.tk, self.case, self.records = OnCallToolkit(case_dir), case, []
        return None

    def _call(self, name, args):
        if self.tk.submission is not None:  # the eval loop stops at an accepted submit
            return ENDED
        result = self.tk.call(name, {k: v for k, v in args.items() if v is not None})
        self.records.append((self.tk.calls[-1], result))
        if self.tk.submission is not None:  # this call was the accepted submit: the rollout ends on it
            return ENDED
        return json.dumps(result, default=str)  # exactly what agents/loop.py puts in a tool message

    def get_reward(self):
        ranks = (self.tk.submission or {}).get("ranks", [])
        return reward(ranks, self.records, self.table[self.case], self.tk.task["candidate_services"],
                      self.ev, self.weights)


def _tool_method(name):
    def method(self, **kwargs):
        return self._call(name, kwargs)
    method.__name__ = method.__qualname__ = name
    method.__doc__ = f"The {name} agent tool."
    return method


for _name in TOOL_NAMES:  # TRL finds tools as the env's public methods and calls them by name
    setattr(OnCallEnv, _name, _tool_method(_name))


def use_eval_tool_schemas(trainer):
    """Render TOOL_SPECS, not schemas TRL derives from the methods, so the prompt matches eval exactly."""
    names = sorted(m.__name__ for m in trainer._env_tools[None])
    if names != sorted(TOOL_NAMES):
        raise RuntimeError(f"environment tools {names} differ from TOOL_SPECS {sorted(TOOL_NAMES)}")
    trainer._env_tools[None] = TOOL_SPECS


def end_at_submit(trainer_cls):
    """TRL drops a tool result that would overrun max_completion_length and ends that rollout, keeping the
    completion up to the call. Give ENDED an over-long suffix so the accepted submit is the rollout's last turn."""
    class EndAtSubmit(trainer_cls):
        def _get_tool_suffix_ids(self, tool_messages):
            if any(m["content"] == ENDED for m in tool_messages):
                return [self.processing_class.pad_token_id] * (self.max_completion_length + 1)
            return super()._get_tool_suffix_ids(tool_messages)
    return EndAtSubmit


def rows(cfg, table):
    """(train rows, val rows): one per (case, mode, seed) view that exists. Val rows are the cases SFT held out
    (its rows.csv), on the first seed only, so the in-training check runs on cases neither stage trained on."""
    import pandas as pd

    g = cfg["grpo"]
    split = config.load_split(cfg)["train"]
    sft_rows = pd.read_csv(config.ROOT / g["adapter"] / ".." / "rows.csv")  # written by `onset sft-train`
    val = set(sft_rows[sft_rows.part == "val"].case)
    keep = {tuple(p) for p in json.loads((config.ROOT / g["pairs"]).read_text())["pairs"]} if g.get("pairs") else None
    out = {"train": [], "val": []}
    for ds, ids in split.items():
        for seed in g["seeds"]:
            sc = config.scoped(cfg, "train", ds, seed)
            for mode in g["modes"]:
                for case in ids:
                    d = view_dir(sc, mode) / "cases" / case
                    if not d.exists() or (case in val and seed != g["seeds"][0]):  # no page; val: one variant
                        continue
                    if case not in val and keep is not None and (case, mode) not in keep:  # no signal in the probe
                        continue
                    if case not in table:
                        raise SystemExit(f"{case} has no reward-table entry")
                    task = json.loads((d / "task.json").read_text())
                    out["val" if case in val else "train"].append({
                        "prompt": [{"role": "system", "content": prompts.SYSTEM},
                                   {"role": "user", "content": prompts.case_prompt(task)}],
                        "case_dir": str(d), "case": case, "mode": mode, "seed": seed})
    return out["train"], out["val"]


def text_only_vllm():
    """TRL builds vLLM's LLM itself with no way to pass engine options: add the ones eval serves Qwen3.5 with."""
    import functools

    import trl.generation.vllm_generation as vg
    if not getattr(vg.LLM, "_onset", False):
        vg.LLM = functools.partial(vg.LLM, language_model_only=True, gdn_prefill_backend="triton")
        vg.LLM._onset = True


def train(cfg, out, max_steps=None):
    import torch
    from datasets import Dataset
    from peft import PeftModel
    from transformers import AutoModelForImageTextToText, AutoTokenizer
    from trl import GRPOConfig, GRPOTrainer
    from trl.chat_template_utils import add_response_schema

    g, t = cfg["grpo"], cfg["sft"]["train"]
    out = Path(out)
    if (out / "adapter" / "adapter_config.json").exists():  # a chained slot after the run finished
        print(f"already done -> {out / 'adapter'}", flush=True)
        return
    table = json.loads((cfg["paths"]["grpo"] / "reward_table.json").read_text())
    train_rows, val_rows = rows(cfg, table)
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.toml").write_text(config.dump(cfg))
    print(f"train {len(train_rows)} prompts, val {len(val_rows)} prompts", flush=True)

    text_only_vllm()
    tok = add_response_schema(AutoTokenizer.from_pretrained(t["base"]))  # TRL parses tool calls with it
    model = AutoModelForImageTextToText.from_pretrained(t["base"], dtype=torch.bfloat16, attn_implementation="sdpa")
    model = PeftModel.from_pretrained(model, str(config.ROOT / g["adapter"]), is_trainable=True)
    s = next(m for m in cfg["local"]["models"] if m["name"] == "qwen35-9b")["sampling"]  # eval's sampling
    args = GRPOConfig(
        output_dir=str(out), learning_rate=g["lr"], max_steps=max_steps or g["max_steps"],
        num_generations=g["num_generations"], per_device_train_batch_size=1,
        gradient_accumulation_steps=g["num_generations"] * g["prompts_per_step"],
        max_completion_length=g["max_completion_length"], max_tool_calling_iterations=cfg["local"]["max_steps"],
        temperature=s["temperature"], top_p=s["top_p"], top_k=s["top_k"],
        vllm_importance_sampling_mode=g["is_mode"], vllm_importance_sampling_clip_max=g["is_clip_max"],
        chat_template_kwargs={"enable_thinking": False},
        use_vllm=True, vllm_mode="colocate", vllm_gpu_memory_utilization=g["vllm_memory"],
        vllm_max_model_length=g["max_completion_length"] + g["max_prompt_tokens"], vllm_enable_sleep_mode=True,
        bf16=True, gradient_checkpointing=True, gradient_checkpointing_kwargs={"use_reentrant": False},
        beta=g["beta"], logging_steps=1, log_completions=True, num_completions_to_print=2,
        save_steps=g["save_steps"], eval_strategy="steps", eval_steps=g["eval_steps"],
        per_device_eval_batch_size=g["num_generations"], num_generations_eval=g["num_generations"],
        report_to="none", seed=t["seed"], remove_unused_columns=False)
    trainer = end_at_submit(GRPOTrainer)(model=model, args=args, processing_class=tok,
                          train_dataset=Dataset.from_list(train_rows), eval_dataset=Dataset.from_list(val_rows),
                          environment_factory=lambda: OnCallEnv(table, cfg["evidence"], g["reward"]))
    use_eval_tool_schemas(trainer)
    trainer.train(resume_from_checkpoint=any(out.glob("checkpoint-*")))
    model.save_pretrained(out / "adapter")
    (out / "log_history.json").write_text(json.dumps(trainer.state.log_history, indent=1))
    print(f"done -> {out / 'adapter'}", flush=True)
