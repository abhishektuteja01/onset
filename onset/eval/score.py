"""Grade every run against the answers and rebuild the results store. Eval code is the only code that reads answers."""

import json

import duckdb
import pandas as pd

from onset.config import load_split
from onset.env.views import view_dir
from onset.eval.answers import load_answers
from onset.eval.evidence import check, load_records, look, service_of


def score_one(pred, answer, services):
    svcs = [service_of(r, services) for r in pred["ranks"]]
    uniq = list(dict.fromkeys(s for s in svcs if s))
    ind = [r.strip().lower() for r in pred["ranks"]]
    return {"svc@1": int(uniq[:1] == [answer["service"]]),
            "svc@3": int(answer["service"] in uniq[:3]),
            "ind@1": int(ind[:1] == [f"{answer['service']}_{answer['indicator']}"]),
            "submitted": int(bool(pred["ranks"]))}


def load_preds(run_dir, model):
    if model == "baro":
        return [json.loads(l) for l in open(run_dir / "preds.jsonl")]
    return [json.loads(p.read_text()) for p in sorted(run_dir.glob("*/prediction.json"))]


ABLATION = ("oracle", "exact", "oncall", "widedelay")  # step 3: one thing changes between neighbours


def ablation_cases(cfg):
    """Cases present in every paged arm's view, so the arms are compared on the same cases."""
    sets = [set(json.loads((view_dir(cfg, m) / "manifest.json").read_text())["case_ids"])
            for m in ABLATION[1:] if (view_dir(cfg, m) / "manifest.json").exists()]
    return set.intersection(*sets) if len(sets) == len(ABLATION) - 1 else set()


def score_runs(cfg):
    """(runs, calls): one row per (mode, model, case) and one per tool call. Folders are named <mode>-<model>."""
    answers, ev = load_answers(cfg), cfg["evidence"]
    split = {c: k for k in ("test", "dev", "train") for ids in load_split(cfg)[k].values() for c in ids}
    alerts = cfg["paths"]["views"] / f"oncall-{cfg['cases']['dataset']}.alerts.csv"
    page = pd.read_csv(alerts).set_index("case_id")["alert_source"].to_dict() if alerts.exists() else {}
    common = ablation_cases(cfg)
    rows, calls, gone = [], [], 0
    for d in sorted(cfg["paths"]["runs"].iterdir()):
        if not d.is_dir():
            continue
        mode, model = d.name.split("-", 1)
        for p in load_preds(d, model):
            ans = answers[p["case_id"]]
            task_file = view_dir(cfg, mode) / "cases" / p["case_id"] / "task.json"
            if not task_file.exists():  # case not in the current view (e.g. no page); a stale run
                gone += 1
                continue
            task = json.loads(task_file.read_text())
            usage, svcs = p.get("usage") or {}, task["candidate_services"]
            key = {"mode": mode, "model": model, "case": p["case_id"]}
            records = None if model == "baro" else load_records(d / p["case_id"])
            for c, r in records or []:
                root_look, passes = look(c, r, ans["service"], svcs, ev)
                calls.append({**key, "seq": c["seq"], "tool": c["tool"], "args": json.dumps(c.get("args") or {}),
                              "ok": c["ok"], "root_look": root_look, "root_change": passes, "ms": c.get("ms")})
            rows.append({**key, "split": split.get(p["case_id"]), "fault": ans["fault"],
                         "page": page.get(p["case_id"]), "in_ablation": p["case_id"] in common,
                         **score_one(p, ans, svcs),
                         **({} if model == "baro" else check(records, ans["service"], svcs, ev)),
                         "calls": p.get("tool_calls", 0), "pivot_moves": p.get("pivot_moves", 0),
                         "cost": usage.get("cost_usd") or 0, "wall_s": usage.get("wall_time_s") or 0,
                         "input_tokens": usage.get("input_tokens"), "output_tokens": usage.get("output_tokens")})
    if gone:
        print(f"skipped {gone} prediction(s) for cases not in the current views")
    return pd.DataFrame(rows), pd.DataFrame(calls)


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
    g = df.groupby(["model", "mode"]).agg(n=("case", "size"), svc1=("svc@1", "mean"), svc3=("svc@3", "mean"),
                                           ind1=("ind@1", "mean"), submitted=("submitted", "mean"),
                                           supported=("supported_correct", "mean"),
                                           calls=("calls", "mean"), pivot_moves=("pivot_moves", "mean"),
                                           cost=("cost", "mean"), wall_s=("wall_s", "mean"))
    by_fault = df.pivot_table(index=["model", "fault"], columns="mode", values="svc@1", aggfunc="mean")
    return g, by_fault


def summarize_ablation(df):
    """svc@1 per arm on the shared cases, overall and by page type; n is cases per cell."""
    d = df[df.in_ablation & df["mode"].isin(ABLATION)]
    if d.empty:
        return d
    d = pd.concat([d, d.assign(page="all")])
    t = d.pivot_table(index=["model", "page"], columns="mode", values="svc@1", aggfunc="mean")
    t = t[[m for m in ABLATION if m in t]]
    t["n"] = d[d["mode"] == "oncall"].groupby(["model", "page"]).size()
    return t
