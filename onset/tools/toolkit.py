"""The investigation tools: RCAEval's CaseToolkit over a cropped window, with a movable pivot."""

import copy
import functools
import json
import os
import re
from re import _constants, _parser

import numpy as np
from RCAEval.agent.toolkit import TOOLS as RCA_TOOLS
from RCAEval.agent.toolkit import CaseToolkit, ToolError, clamp
from RCAEval.io.time_series import preprocess

from onset import config
from onset.env.views import KNOWN_START
from onset.eval.evidence import service_of

PIVOT_TOOLS = ("get_metric", "rank_anomalies", "search_logs", "trace_summary")


def _tools():
    tools = copy.deepcopy(RCA_TOOLS)
    for t in tools:
        t["description"] = t["description"].replace("the inject time", "the pivot time").replace("inject time", "pivot time")
        if t["name"] == "describe_case":
            t["description"] = ("Overview of the case: system, what is known about when the problem started, "
                                "the telemetry window, available telemetry and candidate services. Call this first.")
        if t["name"] == "rank_anomalies":
            t["description"] = (
                "Series ranked by how far they rise after the pivot time. For metrics, the score is the peak after "
                "the pivot minus the normal level, divided by the series' normal range before the pivot, so a series "
                "that bursts in normal times scores low; by_service gives each candidate service's best series. "
                "Other modalities use a robust z-score. "
                "modality: metrics, logs (log template counts), trace_latency or trace_errors.")
        if t["name"] in PIVOT_TOOLS:
            t["parameters"]["properties"]["pivot"] = {
                "type": "integer",
                "description": "Unix seconds to split before/after at. Defaults to the case's pivot time.",
            }
    return tools


TOOLS = _tools()


def nested_repeat(tree, inside=False):
    """True for a pattern like (a+)+, which can take Python's regex engine hours on one log line."""
    for op, arg in tree:
        parts, repeats = [], False
        if op in (_constants.MAX_REPEAT, _constants.MIN_REPEAT):
            repeats, parts = arg[1] == _constants.MAXREPEAT, [arg[2]]
        elif op is _constants.SUBPATTERN:
            parts = [arg[3]]
        elif op is _constants.BRANCH:
            parts = arg[1]
        if (repeats and inside) or any(nested_repeat(p, inside or repeats) for p in parts):
            return True
    return False


@functools.cache
def tool_settings():
    """[tools] from configs/default.toml: every constructor (MCP server, local loop, BARO) gets the same."""
    return config.load()["tools"]


class OnCallToolkit(CaseToolkit):
    """CaseToolkit over a cropped window, with a movable before/after pivot."""

    def __init__(self, case_dir):
        # CaseToolkit.__init__ reads task["inject_time"], which the views drop, so it is not called
        self.case_dir = str(case_dir)
        with open(os.path.join(self.case_dir, "task.json")) as f:
            self.task = json.load(f)
        self.calls, self.submission, self._cache = [], None, {}
        # RCAEval's tools split before/after at self.inject_time; here it holds the pivot
        self.default_pivot = self.inject_time = self.task["pivot_time"]
        self.window = {"start": self.task["data_start"], "end": self.task["data_end"]}
        self.settings = tool_settings()

    def _crop(self, df, col):
        return df[(df[col] >= self.window["start"]) & (df[col] <= self.window["end"])].reset_index(drop=True)

    def metrics(self):
        return self._crop(super().metrics(), "time")

    def series(self, modality):
        return self._crop(super().series(modality), "time")

    def logs(self):
        return self._crop(super().logs(), "t")

    def traces(self):
        return self._crop(super().traces(), "t")

    def call(self, name, args=None):
        args = dict(args or {})
        pivot = args.pop("pivot", None) if name in PIVOT_TOOLS else None
        if pivot is not None:
            try:
                pivot = int(float(pivot))
                inside = self.window["start"] < pivot < self.window["end"]
            except (TypeError, ValueError, OverflowError):   # "alert", nan, inf, a list
                inside = False
            if not inside:
                err = f"pivot must be inside the telemetry window {self.window['start']}..{self.window['end']}"
                self.calls.append({"seq": len(self.calls) + 1, "tool": name, "args": {**args, "pivot": pivot},
                                   "ok": False, "error": err, "result_chars": 0, "ms": 0})
                return {"error": err}
        self.inject_time = pivot or self.default_pivot
        try:
            result = super().call(name, args)
        finally:
            self.inject_time = self.default_pivot
        if pivot is not None:
            self.calls[-1]["args"]["pivot"] = pivot
        return result

    def search_logs(self, service=None, pattern=None, start=None, end=None, limit=None):
        try:
            slow = pattern and nested_repeat(_parser.parse(pattern))
        except re.error:
            slow = False   # RCAEval's tool reports an invalid pattern
        if slow:
            raise ToolError("this pattern repeats a repeat, like (a+)+, and could run for hours; use a simpler one")
        return super().search_logs(service, pattern, start, end, limit)

    def describe_case(self):
        out = super().describe_case()
        for k in ("inject_time", "standard_window"):
            out.pop(k, None)
        out["telemetry_window"] = self.window
        out["pivot_time"] = self.default_pivot
        if self.task["mode"] in KNOWN_START:
            out["fault_start_time"] = self.default_pivot
        else:
            out["alert"] = {"fired_at": self.task["alert_time"], "text": self.task["alert_text"]}
            out["now"] = self.window["end"]
        return out

    def get_metric(self, name, start=None, end=None, points=None):
        out = super().get_metric(name, start, end, points)
        out["before_pivot"], out["after_pivot"] = out.pop("before_inject"), out.pop("after_inject")
        return out

    def baro(self, top_k, pivot=None):
        """Plain BARO metric ranking at a pivot (default: the case's), for the BARO baseline, not the agent."""
        self.inject_time = pivot or self.default_pivot
        try:
            return super().rank_anomalies("metrics", top_k)
        finally:
            self.inject_time = self.default_pivot

    def rank_anomalies(self, modality="metrics", top_k=None):
        if modality != "metrics":
            return super().rank_anomalies(modality, top_k)
        top_k = clamp(top_k, 20, 1, 100)
        cfg, pivot = self.settings, self.inject_time
        data = self.standard_metrics()
        times = data["time"].to_numpy()
        # same series as BARO: preprocess each side, keep the columns both sides keep
        before = preprocess(data[times < pivot], dataset=self.task["dataset"])
        after = preprocess(data[times >= pivot], dataset=self.task["dataset"])
        cols = [c for c in before.columns if c in after.columns]
        base = before[times[times < pivot] < pivot - cfg["rank_baseline_margin_s"]]
        if len(base) < cfg["rank_min_baseline"]:
            base = before
        ranked = []
        for c in cols:
            b, a = base[c].to_numpy(float), after[c].to_numpy(float)
            med = float(np.median(b))
            scale = max(float(b.max() - b.min()), cfg["rank_floor_frac"] * abs(med), cfg["rank_floor_abs"])
            ranked.append({"name": c, "score": round((float(a.max()) - med) / scale, 3)})
        ranked.sort(key=lambda r: r["score"], reverse=True)
        out = {"modality": modality, "ranked": ranked[:top_k], "n_series": len(ranked)}
        if cfg["rank_services"]:
            services = self.task["candidate_services"]
            best = {}
            for r in ranked:  # sorted, so the first series seen for a service is its best
                svc = service_of(r["name"], services)
                if svc and svc not in best:
                    best[svc] = {"service": svc, "series": r["name"], "score": r["score"]}
            out["by_service"] = list(best.values()) + [{"service": s, "series": None, "score": None}
                                                       for s in services if s not in best]
        return out

    def trace_summary(self, service=None, start=None, end=None, top_k=None):
        top_k = clamp(top_k, 20, 1, 100)
        out = super().trace_summary(service, start, end, 100)
        for r in out["rows"]:  # change also sees a p50 jump, which the p90 ratio alone misses
            b, a = r["before"], r["after"]
            if b and a:
                change = max(a["p90_ms"] / max(b["p90_ms"], 1e-3), a["p50_ms"] / max(b["p50_ms"], 1e-3))
                if "errors" in b:
                    change += (a["errors"] / a["requests"] - b["errors"] / b["requests"]) * 10
                r["change"] = round(change, 2)
        out["rows"] = sorted(out["rows"], key=lambda r: r["change"], reverse=True)[:top_k]
        return out
