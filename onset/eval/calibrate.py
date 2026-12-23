"""Confidence calibration for the app (step 14): how often each (agreement, verified) bucket is right on dev.

Eval code: it reads the answers, and writes only per-bucket counts (no case ids, no answers) for the app.
Dev runs only: test cases never tune anything (rule 3).
"""

import json

from onset import config
from onset.app import _run_result, bucket_key, consensus
from onset.config import load_split
from onset.eval.answers import load_answers


def calibrate(cfg, model):
    """{bucket key: {"n", "correct"}} over dev cases with at least [app] runs repeats of the model's on-call runs."""
    want, ev, out, cases = cfg["app"]["runs"], cfg["evidence"], {}, 0
    for ds in load_split(cfg)["dev"]:
        c = config.scoped(cfg, "dev", ds)
        answers, run_dir = load_answers(c), c["paths"]["runs"] / f"oncall-{model}"
        views = c["paths"]["views"] / f"oncall-{ds}" / "cases"
        for case in sorted(p.name for p in views.iterdir()) if views.exists() else []:
            recs = [run_dir / f"r{k}" / case for k in range(1, want + 1)]
            if not all((r / "prediction.json").exists() for r in recs):
                continue
            services = json.loads((views / case / "task.json").read_text())["candidate_services"]
            runs = [_run_result(json.loads((r / "prediction.json").read_text()), r) for r in recs]
            con = consensus(runs, services, ev)
            b = out.setdefault(bucket_key(con), {"n": 0, "correct": 0})
            b["n"] += 1
            b["correct"] += int(con["pick"] == answers[case]["service"])
            cases += 1
    return out, cases
