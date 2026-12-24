"""The on-call app (step 14, D-020): a page goes in, an incident note comes out.

A LangGraph graph around the plain loop (D-010):

    intake --Send x N--> investigate --> verify --(split or unbacked, once)--Send x M--> investigate
                                            \\--> note --> review (interrupt: a human approves) --> END

Each investigate is one run of the model through the same loop, tools and prompt it was trained and
tested with, so the step 13 score holds for the app. verify applies evidence check v1's rule to the
runs' consensus pick: the model's own answer, never the true one. Evidence in the note is copied from
tool results, never from the model's reasoning text. Confidence is the dev accuracy of the run's
(agreement, verified) bucket, from `onset app-calibrate`.
"""

import json
import operator
from collections import Counter
from pathlib import Path
from typing import Annotated, TypedDict

from langgraph.graph import END, START, StateGraph
from langgraph.types import Send, interrupt

from onset import trace
from onset.eval.evidence import _trace_row, best_split, check, load_records, look, service_of


class State(TypedDict, total=False):
    case_dir: str
    model: str
    case_id: str
    page: str
    services: list
    runs: Annotated[list, operator.add]   # every investigate appends one run; parallel branches merge here
    rounds: int
    consensus: dict
    note: dict
    decision: dict


# ---- pure logic: shared with calibration (onset/eval/calibrate.py), so the app and its numbers agree ----

def top_service(ranks, services):
    """The first ranked entry that names a candidate service, or None (no submit, or nothing valid)."""
    return next((s for s in (service_of(r, services) for r in ranks) if s), None)


def consensus(runs, services, ev):
    """The runs' pick, how many agree on it, and whether its own data backs it (evidence check v1).

    runs: [{"ranks", "records"}]. A run with no submit counts in the total, so it lowers agreement:
    one answer from three runs is not "all agree".
    """
    tops = [top_service(r["ranks"], services) for r in runs]
    counts = Counter(t for t in tops if t)
    if not counts:
        return {"pick": None, "agree": 0, "total": len(runs), "bucket": "split", "verified": False, "indicator": None}
    pick, agree = counts.most_common(1)[0]   # a tie goes to the pick seen first
    share = agree / len(runs)
    bucket = "all" if share == 1 else "majority" if share > 0.5 else "split"
    backing = [r for r, t in zip(runs, tops) if t == pick]
    verified = bool(any(check(r["records"], pick, services, ev)["supported"] for r in backing if r["records"] is not None))
    first = next(x.strip().lower() for x in backing[0]["ranks"] if service_of(x, services) == pick)
    indicator = first[len(pick) + 1:] or None   # "currencyservice_socket" -> "socket"; a bare service -> None
    return {"pick": pick, "agree": agree, "total": len(runs), "bucket": bucket, "verified": verified,
            "indicator": indicator}


def bucket_key(c):
    return f"{c['bucket']}+{'verified' if c['verified'] else 'unverified'}"


def evidence(runs, pick, services, ev, limit):
    """Lines that back the pick, each computed from one tool result on the pick's own data, strongest first."""
    seen, lines = set(), []
    for r in runs:
        for call, result in r["records"] or []:
            if call["tool"] == "submit" or not look(call, result, pick, services, ev)[1]:
                continue
            if call["tool"] == "get_metric":
                shift, k, before, after = best_split([v for _, v in result["series"]], ev["min_points"],
                                                     ev["sd_floor_frac"])
                key = ("metric", result["name"])
                item = {"kind": "metric", "name": result["name"], "before": round(before, 3),
                        "after": round(after, 3), "shift_sd": round(float(min(shift, 1e6)), 1),
                        "at": result["series"][k][0], "strength": shift}
                text = f"{result['name']}: {item['before']} -> {item['after']} ({item['shift_sd']} sd) from t={item['at']}"
            else:  # trace_summary
                rows = [x for x in result["rows"] if str(x.get("service", "")).lower() == pick]
                row = max(rows, key=_trace_row)
                key = ("trace", row["operation"])
                b, a = row["before"], row["after"]
                item = {"kind": "trace", "name": f"{row['service']} {row['operation']}", "before": b["p90_ms"],
                        "after": a["p90_ms"], "errors": [b.get("errors"), a.get("errors")], "strength": float(_trace_row(row))}
                text = (f"trace {item['name']}: p90 {b['p90_ms']} -> {a['p90_ms']} ms, "
                        f"errors {b.get('errors', 0)}/{b['requests']} -> {a.get('errors', 0)}/{a['requests']}")
            if key not in seen:
                seen.add(key)
                lines.append({**item, "text": text})
    lines.sort(key=lambda x: -x["strength"])
    return [{k: v for k, v in x.items() if k != "strength"} for x in lines[:limit]]


def confidence(c, calibration, labels):
    """The bucket's dev accuracy and a label; None when the bucket has no dev runs."""
    b = calibration.get(bucket_key(c), {"n": 0, "correct": 0})
    acc = b["correct"] / b["n"] if b["n"] else None
    label = "unknown" if acc is None else next((name for name, lo in labels if acc >= lo), "low")
    return {"label": label, "dev_accuracy": None if acc is None else round(acc, 2), "dev_n": b["n"]}


# ---- the graph ----

def build(runner, settings, ev, calibration, checkpointer=None, tracer=None):
    """The compiled graph.

    runner(case_dir, k) -> {"ranks", "records", "stop", "usage"}: one investigation, run number k.
    settings: [app]. calibration: {bucket key: {"n", "correct"}} from `onset app-calibrate`.
    tracer: an onset.trace.Tracer, or None. investigate is traced by its runner; review is a pause, not work.
    """
    labels = sorted(settings["confidence"].items(), key=lambda x: -x[1])

    def intake(s):
        task = json.loads((Path(s["case_dir"]) / "task.json").read_text())
        return {"case_id": task["case_id"], "page": task["alert_text"], "services": task["candidate_services"],
                "rounds": 1}

    def fan_out(s, n):
        start = len(s.get("runs") or []) + 1
        return [Send("investigate", {"case_dir": s["case_dir"], "k": k}) for k in range(start, start + n)]

    def investigate(s):
        return {"runs": [{**runner(s["case_dir"], s["k"]), "k": s["k"]}]}

    def verify(s):
        runs = sorted(s["runs"], key=lambda r: r["k"])
        return {"consensus": consensus(runs, s["services"], ev)}

    def settled(s):
        """Done when every run agrees and the pick's own data backs it, or the extra rounds are used up."""
        c = s["consensus"]
        return (c["bucket"] == "all" and c["verified"]) or s["rounds"] > settings["max_extra_rounds"]

    def more(s):  # counts the round; its runs go out on the edge below
        return {"rounds": s["rounds"] + 1}

    def note(s):
        c = s["consensus"]
        runs = sorted(s["runs"], key=lambda r: r["k"])
        backing = [r for r in runs if top_service(r["ranks"], s["services"]) == c["pick"]] if c["pick"] else []
        tops = Counter(t for t in (top_service(r["ranks"], s["services"]) for r in runs) if t)
        step = settings["next_step"].get(c["indicator"] or "", settings["next_step"]["default"])
        return {"note": {
            "case_id": s["case_id"], "page": s["page"], "root_cause": c["pick"], "fault": c["indicator"],
            "agreement": f"{c['agree']} of {c['total']} runs", "verified": c["verified"],
            "confidence": confidence(c, calibration, labels),
            "other_suspects": [svc for svc, _ in tops.most_common() if svc != c["pick"]][:2],
            "evidence": evidence(backing, c["pick"], s["services"], ev, settings["evidence_lines"]) if c["pick"] else [],
            "next_step": step.format(service=c["pick"] or "the top suspects"),
            "runs": [{"k": r["k"], "top": top_service(r["ranks"], s["services"]), "stop": r["stop"]} for r in runs],
        }}

    def review(s):
        return {"decision": interrupt({"note": s["note"]})}   # pauses here; resumed with Command(resume=...)

    g = StateGraph(State)
    for name, fn in (("intake", intake), ("investigate", investigate), ("verify", verify), ("more", more),
                     ("note", note), ("review", review)):
        g.add_node(name, tracer.node(name, fn) if tracer and name not in ("investigate", "review") else fn)
    g.add_edge(START, "intake")
    g.add_conditional_edges("intake", lambda s: fan_out(s, settings["runs"]), ["investigate"])
    g.add_edge("investigate", "verify")
    g.add_conditional_edges("verify", lambda s: "note" if settled(s) else "more", ["note", "more"])
    g.add_conditional_edges("more", lambda s: fan_out(s, settings["extra_runs"]), ["investigate"])
    g.add_edge("note", "review")
    g.add_edge("review", END)
    return g.compile(checkpointer=checkpointer)


# ---- runners: one investigation by a local model (vLLM) or Claude, recorded like eval runs ----

def make_runner(cfg, model, out_dir, api_base=None, tracer=None):
    """runner(case_dir, k): run k of the model on the case into out_dir/r<k>/<case_id>/; a finished run is reused."""
    wrap = None
    if model in cfg["claude"]["models"]:
        from onset.agents import claude

        def run(case_dir, k):
            case_dir = Path(case_dir)
            p = claude.run_case("oncall", model, case_dir, out_dir / f"r{k}", cfg["claude"]["timeout_s"])
            return _run_result(p, out_dir / f"r{k}" / case_dir.name)
    else:
        from onset.agents import local as loc

        lcfg = {**cfg["local"], "api_base": api_base or cfg["local"]["api_base"]}
        loc.model_cfg(lcfg, model)   # fail fast on an unknown name
        if tracer:   # GPU cost at the lower price; the first round's runs share the GPU, as in `onset compare`
            usd_per_s = cfg["compare"]["gpu_usd_per_hour"][0] / 3600 / cfg["app"]["runs"]
            wrap = lambda completion, kit: (tracer.completion(completion, model, usd_per_s), tracer.toolkit(kit))

        def run(case_dir, k):
            case_dir = Path(case_dir)
            rec = out_dir / f"r{k}" / case_dir.name
            p = loc.run_case("oncall", case_dir, rec, lcfg, model, wrap)
            return _run_result(p or json.loads((rec / "prediction.json").read_text()), rec)
    return _traced_run(run, tracer, model, out_dir, claude=wrap is None) if tracer else run


def _traced_run(run, tracer, model, out_dir, claude):
    """The runner inside a span. Claude Code runs its own loop, so its run is one model block with the totals."""
    def traced(case_dir, k):
        reused = (out_dir / f"r{k}" / Path(case_dir).name / "prediction.json").exists()
        with tracer.span(f"investigate {k}", "agent", {"case_id": Path(case_dir).name, "run": k},
                         **{"langfuse.observation.metadata.reused": reused}) as s:
            if claude and not reused:
                with tracer.span("claude -p", "generation", **{"gen_ai.request.model": model}) as g:
                    r = run(case_dir, k)
                    trace.output(g, {"ranks": r["ranks"], "tools": [c["tool"] for c, _ in r["records"] or []]})
                    u = r["usage"]
                    trace.usage(g, u.get("input_tokens"), u.get("output_tokens"), u.get("cost_usd"))
            else:
                r = run(case_dir, k)
            trace.output(s, {"ranks": r["ranks"], "stop": r["stop"]})
            return r
    return traced


class RunFailed(Exception):
    """The model never answered (server down, usage limit). Not a vote: the thread stops and can be resumed."""


def _run_result(p, rec):
    if p.get("failed"):
        raise RunFailed(p.get("stop") or "the run failed")
    dropped = set(p.get("dropped_seqs") or [])   # results cut on context overflow: the model never saw them
    records = load_records(rec)
    if records is not None:
        records = [(c, r) for c, r in records if c["seq"] not in dropped]
    return {"ranks": p.get("ranks", []), "records": records, "stop": p.get("stop"), "usage": p.get("usage", {})}


def render(note):
    """The note as Markdown, for a ticket or a chat channel."""
    c = note["confidence"]
    conf = f"{c['label']}" + (f" (dev accuracy {c['dev_accuracy']}, n={c['dev_n']})" if c["dev_n"] else "")
    lines = [f"# Incident note: {note['case_id']}", "", f"**Page:** {note['page']}", "",
             f"**Root cause:** {note['root_cause'] or 'unknown'}" + (f" ({note['fault']})" if note["fault"] else ""),
             "", f"**Confidence:** {conf}; {note['agreement']} agree; own data "
             + ("shows the change" if note["verified"] else "does not show a clear change"), ""]
    if note["other_suspects"]:
        lines += [f"**Other suspects:** {', '.join(note['other_suspects'])}", ""]
    lines += ["**Evidence** (from tool results):"]
    lines += [f"- {e['text']}" for e in note["evidence"]] or ["- none found on the pick's own data"]
    lines += ["", f"**Next step:** {note['next_step']}"]
    return "\n".join(lines) + "\n"
