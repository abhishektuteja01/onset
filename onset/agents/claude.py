"""Run Claude on one case through `claude -p`, with a clean setup (D-006).

Each case is its own process: an empty temp dir, no user settings or CLAUDE.md
(--setting-sources ""), no built-in tools (--tools ""), and only this case's MCP
server. Auth is the logged-in Claude subscription.
"""

import json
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
            "--output-format", "json", "--no-session-persistence", "--disable-slash-commands"]


def run_case(mode, model, case_dir, out_dir, timeout):
    """Investigate one case; returns the prediction. A case with a prediction.json is skipped."""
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
    started, stop = time.time(), None
    try:
        p = subprocess.run(claude_cmd(full_prompt(task), model, cfg), cwd=work, capture_output=True, text=True,
                           timeout=timeout)
        stdout, stop = p.stdout, (None if p.returncode == 0 else f"exit_{p.returncode}")
        (rec / "stderr.txt").write_text(p.stderr[-20000:])
    except subprocess.TimeoutExpired as e:
        stdout, stop = (e.stdout or b"").decode() if isinstance(e.stdout, bytes) else (e.stdout or ""), "timeout"
    shutil.rmtree(work, ignore_errors=True)
    (rec / "stdout.json").write_text(stdout)
    usage = {"wall_time_s": round(time.time() - started, 1)}
    try:
        out = json.loads(stdout)
        u = out.get("usage") or {}
        usage.update(cost_usd=out.get("total_cost_usd"), turns=out.get("num_turns"),
                     input_tokens=sum(int(u.get(k) or 0) for k in
                                      ("input_tokens", "cache_creation_input_tokens", "cache_read_input_tokens")),
                     output_tokens=int(u.get("output_tokens") or 0))
    except (json.JSONDecodeError, TypeError):
        pass
    calls = [json.loads(l) for l in open(rec / "calls.jsonl")] if (rec / "calls.jsonl").exists() else []
    sub = json.loads((rec / "submission.json").read_text()) if (rec / "submission.json").exists() else {"ranks": []}
    pred = {"case_id": case_dir.name, "mode": mode, "model": model, "ranks": sub.get("ranks", []),
            "reasoning": sub.get("reasoning"), "stop": stop or ("submit" if sub.get("ranks") else "no_submit"),
            "tool_calls": len(calls), "pivot_moves": sum(1 for c in calls if "pivot" in c.get("args", {})),
            "usage": usage}
    (rec / "prediction.json").write_text(json.dumps(pred, indent=1))
    return pred
