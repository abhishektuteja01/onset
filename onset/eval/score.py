"""Grade every run against the answers and rebuild the results store. Eval code is the only code that reads answers."""

import json

import duckdb
import pandas as pd
from RCAEval.benchmark.scoring import to_service

from onset import config
from onset.config import load_split
from onset.env.views import MODES, view_dir
from onset.eval.answers import load_answers
from onset.eval.evidence import check, load_records, look, service_of


def score_one(pred, answer, services):
    # a name off the candidate list keeps its place, under RCAEval's rule: carts-db counts as carts, session-db as session
    uniq = list(dict.fromkeys(service_of(r, services) or to_service(r.strip().lower()) for r in pred["ranks"]))
    ind = [r.strip().lower() for r in pred["ranks"]]
    return {"svc@1": int(uniq[:1] == [answer["service"]]),
            "svc@3": int(answer["service"] in uniq[:3]),
            "ind@1": int(ind[:1] == [f"{answer['service']}_{answer['indicator']}"]),
            "submitted": int(bool(pred["ranks"]))}


def grade(pred, records, answer, services, ev):
    """score_one plus the evidence check, over the tool results the model saw."""
    dropped = set(pred.get("dropped_seqs") or [])  # results cut on context overflow: the model never saw them
    seen = records and [(c, r) for c, r in records if c["seq"] not in dropped]
    return {**score_one(pred, answer, services), **check(seen, answer["service"], services, ev)}


NO_RECORDS = ("baro", "prior")  # baselines with no tool records: one preds.jsonl, no evidence check


def load_preds(run_dir, model):
    """[(prediction, folder with its tool records, repeat)]. Repeats live in r<k>/ folders; older runs have none."""
    if model in NO_RECORDS:
        return [(json.loads(l), None, 1) for l in open(run_dir / "preds.jsonl")]
    out = []
    for f in sorted(run_dir.rglob("prediction.json")):
        rep = f.parent.parent.name
        out.append((json.loads(f.read_text()), f.parent, int(rep[1:]) if rep[:1] == "r" and rep[1:].isdigit() else 1))
    return out


ABLATION = ("oracle", "exact", "oncall", "widedelay")  # step 3: one thing changes between neighbours


def ablation_cases(cfg):
    """Cases present in every paged arm's view, so the arms are compared on the same cases."""
    sets = [set(json.loads((view_dir(cfg, m) / "manifest.json").read_text())["case_ids"])
            for m in ABLATION[1:] if (view_dir(cfg, m) / "manifest.json").exists()]
    return set.intersection(*sets) if len(sets) == len(ABLATION) - 1 else set()


def scopes(cfg):
    """(set name, settings) for the pilot runs (runs/) and each split's runs (runs/<split>/<dataset>/)."""
    out = [("pilot", cfg)]
    for split in ("dev", "train", "test"):
        for d in sorted((cfg["paths"]["runs"] / split).glob("*")):
            if not d.is_dir():
                continue
            if d.name[:1] == "s" and d.name[1:].isdigit():  # a view variant: runs/<split>/s<seed>/<dataset>/
                out += [(split, config.scoped(cfg, split, x.name, int(d.name[1:]))) for x in sorted(d.iterdir()) if x.is_dir()]
            else:
                out.append((split, config.scoped(cfg, split, d.name)))
    return out


def score_runs(cfg):
    """(runs, calls): one row per (set, mode, model, case, repeat) and one per tool call."""
    split = {c: k for k in ("test", "dev", "train") for ids in load_split(cfg)[k].values() for c in ids}
    rows, calls = [], []
    for name, c in scopes(cfg):
        r, k = score_scope(c, name, split)
        rows += r
        calls += k
    return pd.DataFrame(rows), pd.DataFrame(calls)


def score_scope(cfg, set_name, split):
    answers, ev = load_answers(cfg), cfg["evidence"]
    alerts = cfg["paths"]["views"] / f"oncall-{cfg['cases']['dataset']}.alerts.csv"
    page = pd.read_csv(alerts).set_index("case_id")["alert_source"].to_dict() if alerts.exists() else {}
    common = ablation_cases(cfg)
    rows, calls, gone, failed = [], [], 0, 0
    for d in sorted(cfg["paths"]["runs"].iterdir()):
        mode, _, model = d.name.partition("-")
        if not d.is_dir() or mode not in MODES:
            continue
        if model not in NO_RECORDS:  # failed runs left without a prediction shrink n; say so
            failed += sum(1 for f in d.rglob("failed.json") if not (f.parent / "prediction.json").exists())
        for p, rec_dir, rep in load_preds(d, model):
            ans = answers[p["case_id"]]
            task_file = view_dir(cfg, mode) / "cases" / p["case_id"] / "task.json"
            if not task_file.exists():  # case not in the current view (e.g. no page); a stale run
                gone += 1
                continue
            task = json.loads(task_file.read_text())
            usage, svcs = p.get("usage") or {}, task["candidate_services"]
            key = {"set": set_name, "dataset": cfg["cases"]["dataset"], "seed": cfg["cases"]["seed"], "mode": mode,
                   "model": model, "case": p["case_id"], "rep": rep}
            records = None if rec_dir is None else load_records(rec_dir)
            dropped = set(p.get("dropped_seqs") or [])
            for c, r in records or []:
                root_look, passes = (False, False) if c["seq"] in dropped else look(c, r, ans["service"], svcs, ev)
                calls.append({**key, "seq": c["seq"], "tool": c["tool"], "args": json.dumps(c.get("args") or {}),
                              "ok": c["ok"], "root_look": root_look, "root_change": passes, "ms": c.get("ms")})
            rows.append({**key, "dir": str(rec_dir or d), "split": split.get(p["case_id"]), "fault": ans["fault"],
                         "page": page.get(p["case_id"]), "in_ablation": p["case_id"] in common,
                         **(score_one(p, ans, svcs) if model in NO_RECORDS else grade(p, records, ans, svcs, ev)),
                         "stop": p.get("stop"), "calls": p.get("tool_calls", 0), "pivot_moves": p.get("pivot_moves", 0),
                         "cost": usage.get("cost_usd") or 0, "wall_s": usage.get("wall_time_s") or 0,
                         "input_tokens": usage.get("input_tokens"), "output_tokens": usage.get("output_tokens")})
    if gone:
        print(f"{set_name}/{cfg['cases']['dataset']}: skipped {gone} prediction(s) for cases not in the current views")
    if failed:
        print(f"{set_name}/{cfg['cases']['dataset']}: {failed} failed run(s) with no prediction (failed.json); n is smaller")
    return rows, calls


def write_store(cfg, runs, calls):
    """Rebuild the DuckDB store from scratch: the run folders are the source of truth, the store is derived.

    It holds answers (fault, grades), so it lives under runs/, which no agent reads (rule 1).
    """
    path = cfg["paths"]["runs"] / "onset.duckdb"
    path.unlink(missing_ok=True)
    with duckdb.connect(str(path)) as db:
        db.register("runs_df", runs)
        db.register("calls_df", calls)
        db.execute("CREATE TABLE runs AS SELECT * FROM runs_df")
        db.execute("CREATE TABLE calls AS SELECT * FROM calls_df")
    return path


def summarize(df):
    """supported is the share of correct (svc@1) answers that pass the evidence check, among runs with records."""
    df = df.assign(supported_correct=df["supported"].where((df["svc@1"] == 1) & df["supported"].notna()).astype(float))
    g = df.groupby(["set", "model", "mode"]).agg(n=("case", "size"), cases=("case", "nunique"), svc1=("svc@1", "mean"), svc3=("svc@3", "mean"),
                                           ind1=("ind@1", "mean"), submitted=("submitted", "mean"),
                                           supported=("supported_correct", "mean"),
                                           calls=("calls", "mean"), pivot_moves=("pivot_moves", "mean"),
                                           out_tok=("output_tokens", "mean"),
                                           cost=("cost", "mean"), wall_s=("wall_s", "mean"))
    by_fault = df.pivot_table(index=["set", "model", "fault"], columns="mode", values="svc@1", aggfunc="mean")
    return g, by_fault


def summarize_ablation(df):
    """svc@1 per arm on the shared cases, overall and by page type; n is cases per cell."""
    d = df[(df["set"] == "pilot") & df.in_ablation & df["mode"].isin(ABLATION)]
    if d.empty:
        return d
    d = pd.concat([d, d.assign(page="all")])
    t = d.pivot_table(index=["model", "page"], columns="mode", values="svc@1", aggfunc="mean")
    t = t[[m for m in ABLATION if m in t]]
    t["n"] = d[d["mode"] == "oncall"].groupby(["model", "page"]).size()
    return t
