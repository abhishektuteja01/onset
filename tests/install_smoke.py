"""Install Onset as a package, outside the repo, and solve a demo incident through its MCP server (CI: install-smoke).

uv run --no-project --with mcp python tests/install_smoke.py <what uvx installs from: a folder or a git URL>
"""

import json
import sys
import tempfile
from pathlib import Path

import anyio
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import get_default_environment, stdio_client

source = str(Path(sys.argv[1]).resolve()) if Path(sys.argv[1]).exists() else sys.argv[1]


async def main(home):
    p = StdioServerParameters(command="uvx", args=["--python", "3.12", "--from", source, "onset", "mcp"], cwd=home,
                              env={**get_default_environment(), "ONSET_HOME": home})
    async with stdio_client(p) as (r, w), ClientSession(r, w) as c:
        await c.initialize()

        async def call(tool, **args):
            return json.loads((await c.call_tool(tool, args)).content[0].text)

        cases = await call("list_cases")
        await call("open_case", case_id="fake-1")
        await call("get_metric", name="cartservice_cpu")
        out = await call("submit", ranks=["cartservice_cpu"])
        extra = await call("open_case", case_id=sys.argv[2]) if len(sys.argv) > 2 else None
    assert out["evidence_check"]["status"].startswith("supported"), out
    assert list(Path(home).glob("runs/mcp/*fake-1/submission.json")), "no record under ONSET_HOME"
    print("PASS install:", len(cases["demo"]), "demo,", len(cases["real_to_download"]), "to download", extra or "")


with tempfile.TemporaryDirectory() as tmp:
    anyio.run(main, tmp)
