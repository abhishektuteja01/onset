"""LoRA SFT of the student on teacher transcripts (step 11). Runs on a GPU node: `onset sft-train`.

The loss covers assistant turns only, and each turn is trained as exactly the text the model writes at
inference: vLLM renders the history with the chat template, adds the generation prompt (for Qwen3.5
thinking off, that prompt already holds the empty think block), and the model writes the rest up to its
end-of-turn token. A template that renders a turn differently once it is history would train a format the
model never sees, so render_spans refuses it rather than train on it.

Settings in [sft.train]. Data is runs/sft/train.jsonl from `onset sft-data`: train cases only (rule 3),
checked again here.
"""

import json
import random
from collections import defaultdict
from pathlib import Path

from onset import config
from onset.train.sft import TRAIN, check_train


def tool_args_as_dicts(messages):
    """Tool-call arguments as dicts, as vLLM passes them to the chat template (its strings are JSON)."""
    out = []
    for m in messages:
        if m.get("tool_calls"):
            m = {**m, "tool_calls": [{**c, "function": {**c["function"], "arguments": json.loads(c["function"]["arguments"] or "{}")}}
                                     for c in m["tool_calls"]]}
        out.append(m)
    return out


def render_spans(tok, messages, tools):
    """(text, spans): the whole rendered transcript, and the character span of each assistant turn
    as the model writes it at inference (after the generation prompt, through its end-of-turn token)."""
    msgs = tool_args_as_dicts(messages)

    def render(ms, gen=False):
        return tok.apply_chat_template(ms, tools=tools, tokenize=False, add_generation_prompt=gen, enable_thinking=False)

    text, spans = render(msgs), []
    for i, m in enumerate(msgs):
        if m["role"] != "assistant":
            continue
        prompt, upto = render(msgs[:i], gen=True), render(msgs[: i + 1])
        if not (upto.startswith(prompt) and text.startswith(upto)):
            raise ValueError(f"message {i}: the chat template renders this turn differently once it is history")
        spans.append((len(prompt), len(prompt) + len(upto[len(prompt):].rstrip())))  # not the newline after the end token
    return text, spans


def encode(tok, messages, tools, max_len):
    """{"input_ids", "labels"} with labels -100 outside assistant turns; None if longer than max_len."""
    text, spans = render_spans(tok, messages, tools)
    e = tok(text, add_special_tokens=False, return_offsets_mapping=True)
    ids = e["input_ids"]
    if len(ids) > max_len:
        return None
    labels = [-100] * len(ids)
    for k, (s, t) in enumerate(e["offset_mapping"]):
        if t > s and any(a <= s and t <= b for a, b in spans):  # a token across a span edge stays masked
            labels[k] = ids[k]
    return {"input_ids": ids, "labels": labels}


def pick_rows(rows, cap, n_val, seed):
    """(train rows, val rows). At most cap rows per case, taken in turn from each (teacher, mode); n_val
    cases are held out whole, so validation loss is measured on cases training never saw."""
    by_case = defaultdict(lambda: defaultdict(list))
    for r in sorted(rows, key=lambda r: (r["seed"], r["rep"])):
        by_case[r["case"]][(r["model"], r["mode"])].append(r)
    cases = sorted(by_case)
    val = set(random.Random(seed).sample(cases, n_val))
    train_rows, val_rows = [], []
    for c in cases:
        groups, kept = by_case[c], []
        while len(kept) < cap and any(groups.values()):
            for g in sorted(groups):
                if groups[g] and len(kept) < cap:
                    kept.append(groups[g].pop(0))
        (val_rows if c in val else train_rows).extend(kept)
    return train_rows, val_rows


def train(cfg, out, max_steps=None):
    """Train the adapter into <out>; resumes from the last epoch checkpoint there. Best epoch by val loss -> <out>/adapter."""
    import pandas as pd
    import torch
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForImageTextToText, AutoTokenizer, Trainer, TrainingArguments

    from onset.agents.local import TOOL_SPECS

    t = cfg["sft"]["train"]
    out = Path(out)
    rows = [json.loads(line) for line in open(cfg["paths"]["sft"] / "train.jsonl")]
    check_train(rows, {c for ids in config.load_split(cfg)[TRAIN].values() for c in ids})
    train_rows, val_rows = pick_rows(rows, t["cap_per_case"], t["val_cases"], t["seed"])

    tok = AutoTokenizer.from_pretrained(t["base"])
    log, sets = [], {}
    for part, rs in (("train", train_rows), ("val", val_rows)):
        sets[part] = []
        for r in rs:
            e = encode(tok, r["messages"], TOOL_SPECS, t["max_len"])
            log.append({**{k: r[k] for k in ("case", "seed", "mode", "model", "rep")}, "part": part if e else "too_long",
                        "tokens": len(e["input_ids"]) if e else None,
                        "trained_tokens": sum(x != -100 for x in e["labels"]) if e else None})
            if e:
                sets[part].append(e)
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(log).to_csv(out / "rows.csv", index=False)
    (out / "config.toml").write_text(config.dump(cfg))  # the exact settings next to the adapter
    print(f"train {len(sets['train'])} rows, val {len(sets['val'])} rows ({len({r['case'] for r in val_rows})} cases), "
          f"dropped too long {sum(x['part'] == 'too_long' for x in log)}", flush=True)

    model = AutoModelForImageTextToText.from_pretrained(t["base"], dtype=torch.bfloat16, attn_implementation="sdpa")
    model = get_peft_model(model, LoraConfig(r=t["lora_r"], lora_alpha=t["lora_alpha"], lora_dropout=t["lora_dropout"],
                                             target_modules=t["lora_targets"], task_type="CAUSAL_LM"))
    model.print_trainable_parameters()

    def collate(batch):  # one row per step (grad_accum makes the batch): no padding
        (b,) = batch
        ids = torch.tensor([b["input_ids"]])
        return {"input_ids": ids, "labels": torch.tensor([b["labels"]]), "attention_mask": torch.ones_like(ids)}

    args = TrainingArguments(
        output_dir=str(out), per_device_train_batch_size=1, per_device_eval_batch_size=1,
        gradient_accumulation_steps=t["grad_accum"], learning_rate=t["lr"], num_train_epochs=t["epochs"],
        max_steps=max_steps or -1, lr_scheduler_type="cosine", warmup_steps=t["warmup_ratio"], bf16=True,
        gradient_checkpointing=True, gradient_checkpointing_kwargs={"use_reentrant": False},
        eval_strategy="steps" if max_steps else "epoch", save_strategy="steps" if max_steps else "epoch",
        eval_steps=max_steps, save_steps=max_steps, load_best_model_at_end=True, metric_for_best_model="eval_loss",
        greater_is_better=False, logging_steps=5, report_to="none", seed=t["seed"], remove_unused_columns=False)
    trainer = Trainer(model=model, args=args, train_dataset=sets["train"], eval_dataset=sets["val"], data_collator=collate)
    trainer.train(resume_from_checkpoint=any(out.glob("checkpoint-*")))
    model.save_pretrained(out / "adapter")  # the best epoch: load_best_model_at_end
    (out / "log_history.json").write_text(json.dumps(trainer.state.log_history, indent=1))
    print(f"best {trainer.state.best_model_checkpoint} eval_loss={trainer.state.best_metric} -> {out / 'adapter'}", flush=True)
