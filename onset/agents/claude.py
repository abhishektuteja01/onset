"""Run Claude on one case through `claude -p`, with a clean setup (D-006).

Each case is its own process: an empty temp dir, no user settings or CLAUDE.md
(--setting-sources ""), no built-in tools (--tools ""), and only this case's MCP
server. Auth is the logged-in Claude subscription.

Output is stream-json: every message of the run, one per line, saved as stream.jsonl, so a run can
become an SFT transcript (onset/train/sft.py). Its last line is the same summary `--output-format json` gave.
"""

import json
import os
import shutil
import subprocess
import sys
import tempfile
import time

from onset.agents.prompts import full_prompt
from onset.tools.mcp_server import SERVER_NAME


def claude_cmd(prompt, model, mcp_config):
    return ["claude", "-p", prompt, "--model", model, "--setting-sources", "", "--tools", "",
            "--mcp-config", str(mcp_config), "--strict-mcp-config", "--allowedTools", f"mcp__{SERVER_NAME}",
            "--output-format", "stream-json", "--verbose", "--no-session-persistence", "--disable-slash-commands"]


def run_case(mode, model, case_dir, out_dir, timeout):
    """Investigate one case; returns the prediction. A case with a prediction.json is skipped.

    An infra failure (crash, timeout, broken output, with no accepted submit) writes failed.json, not
    prediction.json, so a later run retries it; rmtree below clears the old failed.json.
    """
    rec = out_dir / case_dir.name
    if (rec / "prediction.json").exists():
        return json.loads((rec / "prediction.json").read_text())
    shutil.rmtree(rec, ignore_errors=True)
    rec.mkdir(parents=True)
    task = json.loads((case_dir / "task.json").read_text())
    work = tempfile.mkdtemp(prefix="oncall-")
    cfg = f"{work}/mcp.json"
    with open(cfg, "w") as f:
        json.dump({"mcpServers": {SERVER_NAME: {
            "command": sys.executable,
            "args": ["-m", "onset.tools.mcp_server", "--case", str(case_dir), "--record", str(rec)]}}}, f)
    started, stop, code, stderr = time.time(), None, None, ""
    try:
        p = subprocess.run(claude_cmd(full_prompt(task), model, cfg), cwd=work, capture_output=True, text=True,
                           timeout=timeout, stdin=subprocess.DEVNULL)   # else it reads piped input into its prompt
        stdout, code, stderr = p.stdout, p.returncode, p.stderr
        stop = None if code == 0 else f"exit_{code}"
        (rec / "stderr.txt").write_text(stderr[-20000:])
    except subprocess.TimeoutExpired as e:
        text = lambda x: (x or b"").decode(errors="replace") if isinstance(x, bytes) else (x or "")
        stdout, stderr, stop = text(e.stdout), text(e.stderr), "timeout"
    shutil.rmtree(work, ignore_errors=True)
    (rec / "stream.jsonl").write_text(stdout)
    usage, clean = {"wall_time_s": round(time.time() - started, 1)}, False
    try:
        out = final_result(stdout)
        u = out.get("usage") or {}
        usage.update(cost_usd=out.get("total_cost_usd"), turns=out.get("num_turns"),
                     input_tokens=sum(int(u.get(k) or 0) for k in
                                      ("input_tokens", "cache_creation_input_tokens", "cache_read_input_tokens")),
                     output_tokens=int(u.get("output_tokens") or 0))
        clean = not out.get("is_error")
    except (ValueError, TypeError, AttributeError):
        pass
    calls = [json.loads(l) for l in open(rec / "calls.jsonl")] if (rec / "calls.jsonl").exists() else []
    sub = json.loads((rec / "submission.json").read_text()) if (rec / "submission.json").exists() else {"ranks": []}
    pred = {"case_id": case_dir.name, "mode": mode, "model": model, "ranks": sub.get("ranks", []),
            "reasoning": sub.get("reasoning"), "stop": stop or ("submit" if sub.get("ranks") else "no_submit"),
            "tool_calls": len(calls), "pivot_moves": sum(1 for c in calls if "pivot" in c.get("args", {})),
            "usage": usage}
    if not sub.get("ranks") and (stop or not clean):  # infra failure, not a model answer: resume runs it again
        pred.update(stop=stop or "bad_output", returncode=code, stderr=stderr[-2000:], failed=True)
        write_json(rec / "failed.json", pred)
    else:
        write_json(rec / "prediction.json", pred)
    return pred


def final_result(stream):
    """The stream's closing "result" message (cost, turns, usage); raises ValueError if the run never wrote one."""
    for line in reversed(stream.splitlines()):
        try:
            m = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(m, dict) and m.get("type") == "result":
            return m
    raise ValueError("no result message")


def write_json(path, obj):
    """Write via a temp file in the same folder, so a kill mid-write never leaves a half file."""
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(obj, indent=1))
    os.replace(tmp, path)
