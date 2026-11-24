"""MCP server over one oracle/on-call case (pilot). Mirrors RCAEval's server with OnCallToolkit.

python pilot/oncall_mcp.py --case views/oncall-re2-ob/cases/re2-ob-0007 --record runs/x/re2-ob-0007
"""

import argparse
import json
import os
import sys
from os.path import dirname, join

import anyio
import mcp.types as types
from mcp.server.lowlevel import Server
from mcp.server.stdio import stdio_server

sys.path.insert(0, dirname(__file__))
from oncall import TOOLS, OnCallToolkit  # noqa: E402


def serve(case_dir, record_dir):
    os.makedirs(record_dir, exist_ok=True)
    toolkit = OnCallToolkit(case_dir)
    tools = [types.Tool(name=t["name"], description=t["description"], input_schema=t["parameters"]) for t in TOOLS]

    async def on_list_tools(ctx, params):
        return types.ListToolsResult(tools=tools)

    async def on_call_tool(ctx, params):
        result = await anyio.to_thread.run_sync(toolkit.call, params.name, params.arguments or {})
        with open(join(record_dir, "calls.jsonl"), "a") as f:
            f.write(json.dumps({"type": "tool_call", **toolkit.calls[-1]}, default=str) + "\n")
        with open(join(record_dir, "results.jsonl"), "a") as f:
            f.write(json.dumps({"seq": toolkit.calls[-1]["seq"], "result": result}, default=str) + "\n")
        if params.name == "submit" and toolkit.submission is not None:
            with open(join(record_dir, "submission.json"), "w") as f:
                json.dump(toolkit.submission, f)
        return types.CallToolResult(
            content=[types.TextContent(type="text", text=json.dumps(result, default=str))],
            is_error="error" in result,
        )

    server = Server("rcaeval", instructions="Tools for diagnosing one failure case. Start with describe_case; finish with submit.",
                    on_list_tools=on_list_tools, on_call_tool=on_call_tool)

    async def main():
        async with stdio_server() as (r, w):
            await server.run(r, w, server.create_initialization_options())

    anyio.run(main)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--case", required=True)
    ap.add_argument("--record", required=True)
    a = ap.parse_args()
    serve(a.case, a.record)
