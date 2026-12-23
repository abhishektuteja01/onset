"""Evidence check v1 (D-013): did the run look at the root service's own data, and did it show a change?

A look is a tool result that carries the root's own data:
  get_metric on a root metric     -> the returned series, scored without the pivot: the best split's
                                     shift, in units of the before part's noise (sd)
  trace_summary rows for the root -> p90 latency and error rate before/after the run's pivot,
                                     as a ratio either way (|log(after/before)|), filtered or not
Not looks: rank_anomalies (a score in a ranked list is not the root's data) and search_logs
(masking leaves ids in, so one message splits into many groups that show 0 -> n by chance).
"""

import json
import math

import numpy as np


def service_of(entry, services):
    """The candidate service an entry names ("svc" or "svc_indicator"); the longest match wins."""
    entry = entry.strip().lower()
    hits = [s for s in services if entry == s or entry.startswith(s + "_")]
    return max(hits, key=len) if hits else None


def series_shift(values, min_points, sd_floor_frac):
    """Largest shift between the parts before and after any split, in sd of the before part.

    Pivot-free: the agent sees the whole series, wherever the change sits in it.
    """
    return best_split(values, min_points, sd_floor_frac)[0]


def best_split(values, min_points, sd_floor_frac):
    """(shift in sd, split index, before mean, after mean) of the split series_shift scores; index None if too short."""
    x = np.asarray([v for v in values if v is not None], float)
    best = (0.0, None, None, None)
    for k in range(min_points, len(x) - min_points + 1):
        before, after = x[:k], x[k:]
        sd = max(before.std(), sd_floor_frac * abs(before.mean()))
        gap = abs(after.mean() - before.mean())
        shift = gap / sd if sd > 0 else (math.inf if gap > 0 else 0.0)
        if best[1] is None or shift > best[0]:
            best = (shift, k, float(before.mean()), float(after.mean()))
    return best


def log_ratio(before, after):
    """|log(after / before)|: a 2x rise and a 2x drop score the same. A move to or from zero is infinite."""
    if before == after:
        return 0.0
    if before <= 0 or after <= 0:
        return math.inf
    return abs(math.log(after / before))


def _trace_row(row):
    b, a = row.get("before"), row.get("after")
    if not (b and a):
        return 0.0
    scores = [log_ratio(b["p90_ms"], a["p90_ms"])]
    if "errors" in b:
        scores.append(log_ratio(b["errors"] / b["requests"], a["errors"] / a["requests"]))
    return max(scores)


def look(call, result, root, services, ev):
    """(is_root_look, passes) for one tool call. ev is the [evidence] settings."""
    if not call.get("ok") or not isinstance(result, dict) or "error" in result:
        return False, False
    if call["tool"] == "get_metric" and service_of(result.get("name", ""), services) == root:
        shift = series_shift([v for _, v in result.get("series", [])], ev["min_points"], ev["sd_floor_frac"])
        return True, shift >= ev["min_shift_sd"]
    if call["tool"] == "trace_summary":
        rows = [r for r in result.get("rows", []) if str(r.get("service", "")).lower() == root]
        return bool(rows), any(_trace_row(r) >= math.log(ev["min_ratio"]) for r in rows)
    return False, False


def check(records, root, services, ev):
    """{"looked", "supported"} for one run.

    records: [(call, result)] in call order, from calls.jsonl and results.jsonl or a live toolkit.
    None means the run kept no tool results, so the check cannot say (not the same as unsupported).
    """
    if records is None:
        return {"looked": None, "supported": None}
    marks = [look(c, r, root, services, ev) for c, r in records if c["tool"] != "submit"]
    return {"looked": any(m[0] for m in marks), "supported": any(m[1] for m in marks)}


def load_records(run_dir):
    """[(call, result)] from a run folder, or None when it saved no tool results (e.g. pilot Qwen runs)."""
    calls_f, results_f = run_dir / "calls.jsonl", run_dir / "results.jsonl"
    if not (calls_f.exists() and results_f.exists()):
        return None
    results = {r["seq"]: r["result"] for r in map(json.loads, results_f.read_text().splitlines())}
    return [(c, results.get(c["seq"])) for c in map(json.loads, calls_f.read_text().splitlines())]
