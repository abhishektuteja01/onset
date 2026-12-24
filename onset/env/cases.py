"""Share dev on-call cases (D-024): one zip per case on a GitHub release, fetched when a chat first opens it.

`onset pack-cases` (laptop) writes the zips and configs/cases.json, the SHA-256 and size of each. fetch() takes a file
only if it matches that list, so what a user opens is exactly what was audited and packed here.
"""

import hashlib
import io
import json
import os
import shutil
import tempfile
import urllib.request
import zipfile

from onset import config
from onset.env.views import view_dir

DATA = {"metrics.csv", "metrics_raw.csv", "logs.csv", "logts.csv", "traces.csv", "tracets_err.csv", "tracets_lat.csv",
        "log_templates.json"}
CREDIT = "ATTRIBUTION.txt"
TASK_KEYS = {"schema_version", "case_id", "dataset", "system", "files", "candidate_services", "candidate_indicators",
             "answer_format", "mode", "pivot_time", "data_start", "data_end", "alert_time", "alert_text"}
CREDIT_TEXT = """This incident comes from RCAEval: A Benchmark for Root Cause Analysis of Microservice Systems, by Luan Pham
(https://doi.org/10.5281/zenodo.14590730), licensed CC BY 4.0 (https://creativecommons.org/licenses/by/4.0/).
Changed by Onset: telemetry cut to a window around an alert, the alert added, the fault start removed.
"""


def manifest():
    """{case id: {"sha256", "bytes"}}: the cases that can be downloaded."""
    path = config.CONFIGS / "cases.json"
    return json.loads(path.read_text()) if path.exists() else {}


def pack(cfg, out):
    """Zip every dev on-call case into out/. Stops on any file or task field it does not know. Returns the manifest."""
    out.mkdir(parents=True, exist_ok=True)
    listed = {}
    for ds, ids in config.load_split(cfg)["dev"].items():   # ids from the frozen split, never from the folder
        root = view_dir(config.scoped(cfg, "dev", ds), "oncall") / "cases"
        for case_id in ids:
            if not (root / case_id).is_dir():   # no page fired: the case has no on-call view
                continue
            files = {f.name: f for f in (root / case_id).iterdir()}
            task = json.loads(files["task.json"].read_text())
            odd = sorted(files.keys() - DATA - {"task.json"}) + sorted(task.keys() - TASK_KEYS)
            if odd or task["mode"] != "oncall" or task["case_id"] != case_id:
                raise SystemExit(f"{root / case_id}: not a plain on-call case ({', '.join(odd) or task['mode']}); nothing published")
            path = out / f"{case_id}.zip"
            with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as z:
                for name in sorted(files):   # fixed dates, so the same case gives the same zip
                    z.writestr(zipfile.ZipInfo(name), files[name].read_bytes(), zipfile.ZIP_DEFLATED)
                z.writestr(zipfile.ZipInfo(CREDIT), CREDIT_TEXT)
            listed[case_id] = {"sha256": hashlib.sha256(path.read_bytes()).hexdigest(), "bytes": path.stat().st_size}
    return listed


def fetch(cfg, case_id, listed):
    """Download one listed case into [paths] cases; returns its folder. Raises ValueError or OSError, leaving nothing behind."""
    want, final = listed[case_id], cfg["paths"]["cases"] / case_id
    if (final / "task.json").exists():
        return final
    with urllib.request.urlopen(cfg["mcp"]["cases_url"].format(case_id=case_id), timeout=cfg["mcp"]["timeout_s"]) as r:
        body = r.read(want["bytes"] + 1)
    if hashlib.sha256(body).hexdigest() != want["sha256"]:
        raise ValueError(f"the download of {case_id} does not match its fingerprint; not opened")
    final.parent.mkdir(parents=True, exist_ok=True)
    tmp = tempfile.mkdtemp(dir=final.parent)
    try:
        with zipfile.ZipFile(io.BytesIO(body)) as z:
            if odd := set(z.namelist()) - DATA - {"task.json", CREDIT}:   # also any path out of the folder
                raise ValueError(f"unexpected files in {case_id}: {sorted(odd)}")
            z.extractall(tmp)
        try:
            os.replace(tmp, final)
        except OSError:   # another chat's server finished the same download first
            if not (final / "task.json").exists():
                raise
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    return final
