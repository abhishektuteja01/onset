"""The investigation tools: RCAEval's CaseToolkit over a cropped window, with a movable pivot."""

import copy
import json
import os

from RCAEval.agent.toolkit import TOOLS as RCA_TOOLS
from RCAEval.agent.toolkit import CaseToolkit

from onset.env.views import KNOWN_START

PIVOT_TOOLS = ("get_metric", "rank_anomalies", "search_logs", "trace_summary")


def _tools():
    tools = copy.deepcopy(RCA_TOOLS)
    for t in tools:
        t["description"] = t["description"].replace("the inject time", "the pivot time").replace("inject time", "pivot time")
        if t["name"] == "describe_case":
            t["description"] = ("Overview of the case: system, what is known about when the problem started, "
                                "the telemetry window, available telemetry and candidate services. Call this first.")
        if t["name"] in PIVOT_TOOLS:
            t["parameters"]["properties"]["pivot"] = {
                "type": "integer",
                "description": "Unix seconds to split before/after at. Defaults to the case's pivot time.",
            }
    return tools


TOOLS = _tools()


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
            pivot = int(float(pivot))
            if not self.window["start"] < pivot < self.window["end"]:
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
