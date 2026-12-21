"""LoRA SFT: the student trains on exactly the text it writes at inference, only on its own turns,
and validation cases never appear in training."""

import json

import pytest

from onset import config
from onset.agents.local import TOOL_SPECS
from onset.train import lora


@pytest.fixture(scope="module")
def tok():
    transformers = pytest.importorskip("transformers")
    base = config.load()["sft"]["train"]["base"]
    try:
        return transformers.AutoTokenizer.from_pretrained(base)
    except Exception as e:  # offline and not cached
        pytest.skip(f"no tokenizer for {base}: {e}")


def call(i, name, args):
    return {"id": i, "type": "function", "function": {"name": name, "arguments": json.dumps(args)}}


MSGS = [
    {"role": "system", "content": "SYSTEM-PROMPT"},
    {"role": "user", "content": "CASE-PROMPT"},
    {"role": "assistant", "content": "Ranking first.",
     "tool_calls": [call("t1", "describe_case", {}), call("t2", "rank_anomalies", {"modality": "metrics"})]},
    {"role": "tool", "tool_call_id": "t1", "content": "TOOL-RESULT-ONE"},
    {"role": "tool", "tool_call_id": "t2", "content": "TOOL-RESULT-TWO"},
    {"role": "assistant", "content": "", "tool_calls": [call("t3", "submit", {"ranks": ["x_cpu"], "reasoning": "r"})]},
]


def test_render_matches_inference_template(tok):
    text, spans = lora.render_spans(tok, MSGS, TOOL_SPECS)
    turns = [i for i, m in enumerate(MSGS) if m["role"] == "assistant"]
    assert len(spans) == len(turns)
    for i, (a, b) in zip(turns, spans):
        # what vLLM sends before this turn (arguments as dicts, thinking off) is exactly the text before the span
        sent = tok.apply_chat_template(lora.tool_args_as_dicts(MSGS[:i]), tools=TOOL_SPECS, tokenize=False,
                                       add_generation_prompt=True, enable_thinking=False)
        assert text[:a] == sent
        assert "<think>" not in text[a:b] and text[a:b].endswith("<|im_end|>")
    assert "<parameter=modality>\nmetrics" in text[spans[0][0]:spans[0][1]]  # arguments as parameters, not a JSON string

    class HistoryDropsText:  # a template that renders an earlier turn differently from how it was written
        def apply_chat_template(self, ms, add_generation_prompt=False, **_):
            parts = [m["content"] if m["role"] != "assistant" or k == len(ms) - 1 else "<old>" for k, m in enumerate(ms)]
            return "|".join(parts) + ("|A:" if add_generation_prompt else "")

    with pytest.raises(ValueError):
        lora.render_spans(HistoryDropsText(), MSGS, TOOL_SPECS)


def test_loss_mask_assistant_only(tok):
    text, spans = lora.render_spans(tok, MSGS, TOOL_SPECS)
    e = lora.encode(tok, MSGS, TOOL_SPECS, max_len=10**6)
    trained = tok.decode([i for i, l in zip(e["input_ids"], e["labels"]) if l != -100])
    assert trained == "".join(text[a:b] for a, b in spans)  # every token the model writes, and nothing else
    for other in ("SYSTEM-PROMPT", "CASE-PROMPT", "TOOL-RESULT", "<tool_response>"):
        assert other not in trained
    assert trained.count("<|im_end|>") == len(spans)  # each turn learns to stop
    assert lora.encode(tok, MSGS, TOOL_SPECS, max_len=len(e["input_ids"]) - 1) is None  # too long: dropped, never cut


def test_val_cases_disjoint_from_train():
    rows = [{"case": f"c{c}", "seed": s, "rep": 1, "model": m, "mode": "oncall"}
            for c in range(10) for s in range(c + 1) for m in ("haiku", "opus")]
    train, val = lora.pick_rows(rows, cap=3, n_val=2, seed=0)
    train_cases, val_cases = {r["case"] for r in train}, {r["case"] for r in val}
    assert len(val_cases) == 2 and not train_cases & val_cases
    assert train_cases | val_cases == {r["case"] for r in rows}
    assert all(sum(r["case"] == c for r in train + val) <= 3 for c in train_cases | val_cases)
