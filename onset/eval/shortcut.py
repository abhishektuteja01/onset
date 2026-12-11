"""How much the alert delay gives away (PROJECT.md step 2). Reads the true fault start, so it lives in eval.

(a) BARO with its pivot at a fixed guess, alert - median delay, next to BARO at the alert and at the
    true start, all on the on-call view. The median leaves the case itself out.
(b) Where the agents' pivot moves landed: distance to the true start and to the same fixed guess.
"""

import json

import pandas as pd

from onset.env.views import view_dir
from onset.eval.answers import load_answers
from onset.eval.score import score_one
from onset.tools.toolkit import OnCallToolkit


def _inject(cfg, case_id):
    task = cfg["paths"]["agent_tasks"] / cfg["cases"]["dataset"] / "cases" / case_id / "task.json"
    return json.loads(task.read_text())["inject_time"]


def _guesses(alerts, injects):
    """{case: alert - median delay of the other cases}, so a case's own delay never sets its guess."""
    delay = {c: alerts[c] - injects[c] for c in alerts}
    return {c: alerts[c] - int(pd.Series([v for k, v in delay.items() if k != c]).median()) for c in alerts}


def baro_pivots(cfg):
    """(a) One row per on-call case: BARO's service hit@1 at three pivots."""
    answers, top_k = load_answers(cfg), cfg["baro"]["top_k"]
    cases = sorted((view_dir(cfg, "oncall") / "cases").iterdir())
    tasks = {c.name: json.loads((c / "task.json").read_text()) for c in cases}
    injects = {c: _inject(cfg, c) for c in tasks}
    guess = _guesses({c: t["alert_time"] for c, t in tasks.items()}, injects)
    rows = []
    for case in cases:
        c, t = case.name, tasks[case.name]
        row = {"case": c, "fault": answers[c]["fault"], "alert_text": t["alert_text"]}
        for name, pivot in (("alert", None), ("fixed_guess", guess[c]), ("true_start", injects[c])):
            if pivot is not None:  # keep the pivot strictly inside the window, as the tool requires
                pivot = min(max(pivot, t["data_start"] + 1), t["data_end"] - 1)
            args = {"modality": "metrics", "top_k": top_k, **({"pivot": pivot} if pivot else {})}
            r = OnCallToolkit(case).call("rank_anomalies", args)
            pred = {"ranks": [x["name"] for x in r.get("ranked", [])]}
            row[name] = score_one(pred, answers[c], t["candidate_services"])["svc@1"]
        rows.append(row)
    return pd.DataFrame(rows)


def _run_alerts(cfg):
    """{case: alert time} from describe_case results saved in on-call runs. Qwen runs don't save results,
    so all on-call runs share one lookup; they were made on the same views."""
    alerts = {}
    for f in cfg["paths"]["runs"].glob("oncall-*/*/results.jsonl"):
        for line in open(f):
            res = json.loads(line).get("result") or {}
            if "alert" in res:
                alerts[f.parent.name] = res["alert"]["fired_at"]
                break
    return alerts


def agent_pivots(cfg):
    """(b) One row per real pivot move in an on-call run: a pivot set to anything but the alert time.
    Alert times come from the runs themselves, so this works on runs made with older views."""
    alerts = _run_alerts(cfg)
    injects = {c: _inject(cfg, c) for c in alerts}
    guess = _guesses(alerts, injects)
    rows = []
    for d in sorted(cfg["paths"]["runs"].glob("oncall-*")):
        if d.name == "oncall-baro" or not d.is_dir():
            continue
        for case in sorted(p for p in d.iterdir() if p.is_dir() and p.name in alerts):
            c = case.name
            log = case / "calls.jsonl" if (case / "calls.jsonl").exists() else case / "trajectory.jsonl"
            for line in open(log):
                call = json.loads(line)
                p = (call.get("args") or {}).get("pivot") if call.get("type") == "tool_call" else None
                if p is None or int(float(p)) == alerts[c]:
                    continue
                p = int(float(p))
                rows.append({"model": d.name.split("-", 1)[1], "case": c, "seq": call["seq"], "ok": call["ok"],
                             "pivot": p, "alert": alerts[c], "true_start": injects[c], "fixed_guess": guess[c],
                             "off_true_s": p - injects[c], "off_guess_s": p - guess[c]})
    return pd.DataFrame(rows)


def summarize(baro, piv):
    a = baro.assign(page=baro.alert_text.str.contains("anomaly detector").map({True: "detector", False: "slo_rule"}))
    a = a.groupby("page")[["alert", "fixed_guess", "true_start"]].agg(["mean", "size"])
    if piv.empty:
        return a, piv
    piv = piv.assign(closer_to_guess=piv.off_guess_s.abs() < piv.off_true_s.abs())
    last = piv.sort_values("seq").groupby(["model", "case"]).tail(1)
    b = pd.concat({"all": piv, "last per run": last}).reset_index(level=0).rename(columns={"level_0": "which"})
    b = b.groupby(["model", "which"]).agg(pivots=("pivot", "size"), runs=("case", "nunique"),
                                         med_abs_off_true=("off_true_s", lambda s: s.abs().median()),
                                         med_abs_off_guess=("off_guess_s", lambda s: s.abs().median()),
                                         closer_to_guess=("closer_to_guess", "mean"))
    return a, b
