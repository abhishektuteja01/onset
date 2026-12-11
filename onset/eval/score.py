"""Grade every run against the answers. The only code (with eval/cases.py) that reads answers."""

import json

import pandas as pd

from onset.env.views import view_dir
from onset.eval.answers import load_answers


def service_of(entry, services):
    """The candidate service an entry names ("svc" or "svc_indicator"); the longest match wins."""
    entry = entry.strip().lower()
    hits = [s for s in services if entry == s or entry.startswith(s + "_")]
    return max(hits, key=len) if hits else None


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
    """One row per (mode, model, case). Run folders are named <mode>-<model>; anything else is skipped."""
    answers = load_answers(cfg)
    alerts = cfg["paths"]["views"] / f"oncall-{cfg['cases']['dataset']}.alerts.csv"
    page = pd.read_csv(alerts).set_index("case_id")["alert_source"].to_dict() if alerts.exists() else {}
    common = ablation_cases(cfg)
    rows, gone = [], 0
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
            usage = p.get("usage") or {}
            rows.append({"mode": mode, "model": model, "case": p["case_id"], "fault": ans["fault"],
                         "page": page.get(p["case_id"]), "in_ablation": p["case_id"] in common,
                         **score_one(p, ans, task["candidate_services"]),
                         "calls": p.get("tool_calls", 0), "pivot_moves": p.get("pivot_moves", 0),
                         "cost": usage.get("cost_usd") or 0, "wall_s": usage.get("wall_time_s") or 0})
    if gone:
        print(f"skipped {gone} prediction(s) for cases not in the current views")
    return pd.DataFrame(rows)


def summarize(df):
    g = df.groupby(["model", "mode"]).agg(n=("case", "size"), svc1=("svc@1", "mean"), svc3=("svc@3", "mean"),
                                           ind1=("ind@1", "mean"), submitted=("submitted", "mean"),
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
