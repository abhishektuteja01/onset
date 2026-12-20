"""Teacher runs -> SFT transcripts for the student (step 10, D-016).

A train-split Claude run is kept only when it is correct (root service at rank 1), supported (evidence
check v1), ended in an accepted submit, and fits the student's own loop ([local] max_steps turns).
Each kept run becomes the message list onset/agents/loop.py builds for a local model, so the student
trains on the format it will see. Thinking blocks are counted, not kept (the student runs thinking off, D-008).

Grades come from runs/onset.duckdb (built by `onset score`); this module never reads the ground truth itself (rule 1).
"""

import json

import duckdb
import pandas as pd

from onset import config
from onset.agents import prompts
from onset.env.views import view_dir
from onset.tools.mcp_server import SERVER_NAME

TRAIN = "train"  # the only split SFT may read (rule 3); not a setting
TOOL_PREFIX = f"mcp__{SERVER_NAME}__"
META = ("case", "dataset", "seed", "mode", "model", "rep")  # the only run fields an SFT row carries


def transcript(lines, task):
    """(messages, turns, thinking_blocks, thinking_chars) from a stream-json run, in the local loop's format.

    The stream sends one line per content block and runs each tool as soon as its call arrives, so results
    land between blocks of the same turn. Blocks are grouped by message id, and each turn is laid out the
    way the loop sends it: one assistant message, then its tool results in call order. The transcript ends
    at the turn whose submit was accepted; turns is None if none was.
    """
    turns, by_id, owner, results = [], {}, {}, {}  # owner: tool_use id -> turn index
    think_n, think_chars, end = 0, 0, None
    for line in lines:
        ev = json.loads(line)
        if ev.get("parent_tool_use_id"):
            continue
        if ev.get("type") == "assistant":
            m = ev["message"]
            if m.get("id") not in by_id:
                by_id[m.get("id")] = len(turns)
                turns.append({"role": "assistant", "content": "", "tool_calls": []})
            i = by_id[m.get("id")]
            a = turns[i]
            for b in m.get("content") or []:
                if b["type"] == "text" and b["text"].strip():
                    a["content"] = (a["content"] + "\n\n" + b["text"]) if a["content"] else b["text"]
                elif b["type"] in ("thinking", "redacted_thinking"):
                    think_n += 1
                    think_chars += len(b.get("thinking") or "")
                elif b["type"] == "tool_use":
                    a["tool_calls"].append({"id": b["id"], "type": "function",
                                            "function": {"name": b["name"].removeprefix(TOOL_PREFIX),
                                                         "arguments": json.dumps(b.get("input") or {})}})
                    owner[b["id"]] = i
        elif ev.get("type") == "user":
            content = ev["message"].get("content")
            for b in content if isinstance(content, list) else []:
                if b.get("type") != "tool_result" or b.get("tool_use_id") not in owner:
                    continue
                c = b.get("content")
                text = c if isinstance(c, str) else "".join(x.get("text", "") for x in c or [])
                results[b["tool_use_id"]] = text
                i = owner[b["tool_use_id"]]
                call = next(t for t in turns[i]["tool_calls"] if t["id"] == b["tool_use_id"])
                if end is None and call["function"]["name"] == "submit" and accepted(text, b.get("is_error")):
                    end = (i, b["tool_use_id"])
    if end is not None:  # the loop stops right after an accepted submit: nothing later, not even its result
        turns = turns[: end[0] + 1]
        ids = [t["id"] for t in turns[-1]["tool_calls"]]
        turns[-1]["tool_calls"] = turns[-1]["tool_calls"][: ids.index(end[1]) + 1]
    msgs = [{"role": "system", "content": prompts.SYSTEM}, {"role": "user", "content": prompts.case_prompt(task)}]
    for k, a in enumerate(turns):
        last = end is not None and k == len(turns) - 1
        msgs.append(a)
        msgs += [{"role": "tool", "tool_call_id": t["id"], "content": results[t["id"]]}
                 for t in a["tool_calls"] if t["id"] in results and not last]
        if not a["tool_calls"]:
            del a["tool_calls"]  # the loop sends that key only when the model made calls
    return msgs, (len(turns) if end is not None else None), think_n, think_chars


def accepted(text, is_error):
    if is_error:
        return False
    try:
        r = json.loads(text)
    except json.JSONDecodeError:
        return False
    return isinstance(r, dict) and "error" not in r


def drop_reason(run, turns, max_turns):
    """Why a graded teacher run is not training data, or None when it is kept."""
    if run["svc@1"] != 1:
        return "wrong"
    if run["supported"] is not True:
        return "unsupported"
    if run["stop"] != "submit" or turns is None:
        return "no_submit"
    if turns > max_turns:
        return "over_turns"
    return None


def check_train(runs, train_ids):
    """Stop if any run's case is not a train case: dev and test never feed SFT (rule 3)."""
    bad = sorted({r["case"] for r in runs if r["case"] not in train_ids})
    if bad:
        raise SystemExit(f"refusing SFT export: {len(bad)} case(s) not in the train split, e.g. {bad[:3]}")


def sft_row(run, messages, turns):
    return {**{k: run[k] for k in META}, "turns": turns, "messages": messages}


def graded_runs(cfg):
    """Teacher runs on the train split from the results store, as dicts."""
    s = cfg["sft"]
    with duckdb.connect(str(cfg["paths"]["runs"] / "onset.duckdb"), read_only=True) as db:
        df = db.execute("SELECT * FROM runs WHERE \"set\" = ? AND list_contains(?, model) AND list_contains(?, mode)",
                        [TRAIN, s["teachers"], s["modes"]]).df()
    df["supported"] = df["supported"].map(lambda v: True if v is True or v == 1 else (False if v in (False, 0) else None))
    return df.to_dict("records")


def write_sft(cfg):
    """Write <sft>/train.jsonl (kept transcripts) and <sft>/manifest.csv (every teacher run and its drop reason)."""
    runs = graded_runs(cfg)
    check_train(runs, {c for ids in config.load_split(cfg)[TRAIN].values() for c in ids})
    out = cfg["paths"]["sft"]
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    with open(out / "train.jsonl", "w") as f:
        for r in sorted(runs, key=lambda r: (r["case"], r["seed"], r["mode"], r["model"], r["rep"])):
            sc = config.scoped(cfg, TRAIN, r["dataset"], int(r["seed"]))
            task = json.loads((view_dir(sc, r["mode"]) / "cases" / r["case"] / "task.json").read_text())
            stream = f"{r['dir']}/stream.jsonl"
            try:
                lines = open(stream).read().splitlines()
            except FileNotFoundError:  # an older --output-format json run: no transcript to learn from
                lines = None
            msgs, turns, tn, tc = transcript(lines, task) if lines else (None, None, 0, 0)
            drop = "no_stream" if lines is None else drop_reason(r, turns, cfg["local"]["max_steps"])
            rows.append({**{k: r[k] for k in META}, "turns": turns, "drop": drop,
                         "thinking_blocks": tn, "thinking_chars": tc})
            if drop is None:
                f.write(json.dumps(sft_row(r, msgs, turns)) + "\n")
    pd.DataFrame(rows).to_csv(out / "manifest.csv", index=False)
    return rows, out / "train.jsonl"
