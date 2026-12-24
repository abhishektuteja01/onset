"""The installable MCP server (`onset mcp`, D-022): the investigation tools in Claude Code or Claude Desktop.

Unlike mcp_server.py (one case per process, used by every eval run), the chat picks the case: list_cases, open_case,
then the same tools. Only the fake demo incidents and the dev split's on-call views can be opened; a view
that is not on this machine is downloaded (onset/env/cases.py). After submit it
says whether the run's own tool results back the pick (evidence check v1), never whether the pick is right.
A demo, not an eval: a normal chat has other tools, so its runs go to runs/mcp/ and are never scored.
"""

import json
import sys
import tempfile
import threading
from contextlib import redirect_stdout
from datetime import datetime
from pathlib import Path

import anyio
import mcp.types as types
from mcp.server.lowlevel import Server
from mcp.server.stdio import stdio_server

from onset import config
from onset.agents.prompts import SYSTEM, case_prompt
from onset.app import evidence, top_service
from onset.env.cases import fetch, manifest
from onset.env.fake import build_fake
from onset.env.views import view_dir
from onset.eval.evidence import check
from onset.tools.mcp_server import record_call
from onset.tools.toolkit import TOOLS, OnCallToolkit

CASE_TOOLS = [
    {"name": "list_cases", "description": "The incidents you can open: small demo ones, and real ones (some are downloaded when first opened).",
     "parameters": {"type": "object", "properties": {}}},
    {"name": "open_case", "description": "Open one incident by id. Returns the page and how to investigate. "
                                         "The other tools then work on this case until another is opened.",
     "parameters": {"type": "object", "properties": {"case_id": {"type": "string"}}, "required": ["case_id"]}},
]


class Session:
    """The open case and its tool results. Opening another case replaces all of it."""

    def __init__(self, cfg, demo_root):
        self.cfg, self.toolkit, self.records, self.folder = cfg, None, [], None
        self.demo = {d.name: d for d in sorted((view_dir(build_fake(cfg, Path(demo_root)), "oncall") / "cases").iterdir())}
        dev = {i for ids in config.load_split(cfg)["dev"].values() for i in ids}
        self.listed = {i: v for i, v in manifest().items() if i in dev}
        self.lock = threading.Lock()   # a toolkit holds one pivot at a time, so parallel calls take turns

    def cases(self):
        """{case id: folder}: the only folders open_case can reach. Ids come from the frozen split, not from disk."""
        out = dict(self.demo)
        for ds, ids in config.load_split(self.cfg)["dev"].items():
            root = view_dir(config.scoped(self.cfg, "dev", ds), "oncall") / "cases"
            out |= {i: root / i for i in ids if (root / i / "task.json").exists()}
        return out

    def call(self, name, args):
        with self.lock:
            if name == "list_cases":
                here = [i for i in self.cases() if i not in self.demo]
                return {"demo": list(self.demo), "real": here, "real_to_download": sorted(self.listed.keys() - set(here))}
            if name == "open_case":
                return self.open(args.get("case_id"))
            if self.toolkit is None:
                return {"error": "no case is open: call list_cases, then open_case"}
            result = self.toolkit.call(name, args)
            self.records.append((self.toolkit.calls[-1], result))
            record_call(self.folder, self.toolkit, result, name)
            if name == "submit" and "error" not in result:
                result = {**result, "evidence_check": self.verdict()}
            return result

    def open(self, case_id):
        if not isinstance(case_id, str):
            return {"error": "case_id must be a string. Call list_cases for the ids."}
        case_dir = self.cases().get(case_id)
        if case_dir is None and case_id in self.listed:
            try:
                case_dir = fetch(self.cfg, case_id, self.listed)
            except (OSError, ValueError) as e:   # no network, not published, or not the file we packed
                return {"error": f"could not download {case_id}: {e}. The demo cases need no download."}
        if case_dir is None:
            return {"error": f"no such case: {case_id}. Call list_cases for the ids."}
        toolkit = OnCallToolkit(case_dir)
        folder = self.cfg["paths"]["mcp"] / f"{datetime.now():%Y%m%d-%H%M%S-%f}-{case_id}"
        folder.mkdir(parents=True)
        self.toolkit, self.records, self.folder = toolkit, [], folder
        return {"case_id": case_id, "page": case_prompt(toolkit.task), "how_to_investigate": SYSTEM}

    def verdict(self):
        """Do this run's tool results back its own top pick? It never sees the true cause, so it cannot say right or wrong."""
        services, ev = self.toolkit.task["candidate_services"], self.cfg["evidence"]
        pick = top_service(self.toolkit.submission["ranks"], services)
        if pick is None:   # e.g. only carts-db_cpu, a metric of no candidate service
            return {"pick": None, "status": "not checked: no entry names a candidate service", "evidence": []}
        c = check(self.records, pick, services, ev)
        status = ("supported: its own data shows a clear change" if c["supported"] else
                  "not supported: you looked at its data, but it shows no clear change" if c["looked"] else
                  "not supported: you never looked at this service's own metrics or traces")
        lines = evidence([{"records": self.records}], pick, services, ev, self.cfg["app"]["evidence_lines"])
        return {"pick": pick, "status": status, "evidence": [e["text"] for e in lines],
                "note": "This checks the evidence, not the answer: supported does not mean correct."}


def serve(cfg):
    tools = [types.Tool(name=t["name"], description=t["description"], input_schema=t["parameters"])
             for t in CASE_TOOLS + TOOLS]
    prompt = types.Prompt(name="investigate", description="Find the root cause of one incident",
                          arguments=[types.PromptArgument(name="case_id", description="e.g. fake-1", required=True)])

    async def on_list_tools(ctx, params):
        return types.ListToolsResult(tools=tools)

    async def on_list_prompts(ctx, params):
        return types.ListPromptsResult(prompts=[prompt])

    async def on_get_prompt(ctx, params):
        text = (f"Investigate incident {(params.arguments or {}).get('case_id', '')} with the onset tools only. Call open_case, "
                "follow how_to_investigate from its result, and submit. Then tell me the root cause and what the evidence check said.")
        return types.GetPromptResult(messages=[types.PromptMessage(role="user", content=types.TextContent(type="text", text=text))])

    with tempfile.TemporaryDirectory(prefix="onset-demo-") as tmp:
        with redirect_stdout(sys.stderr):   # stdout carries the protocol: one stray print would break it
            session = Session(cfg, tmp)

        async def on_call_tool(ctx, params):
            result = await anyio.to_thread.run_sync(session.call, params.name, params.arguments or {})
            return types.CallToolResult(content=[types.TextContent(type="text", text=json.dumps(result, default=str))],
                                        is_error="error" in result)

        server = Server("onset", instructions="Tools to find the root cause of a microservice incident. Start with list_cases or "
                                              "open_case; finish with submit.",
                        on_list_tools=on_list_tools, on_call_tool=on_call_tool,
                        on_list_prompts=on_list_prompts, on_get_prompt=on_get_prompt)

        async def main():
            async with stdio_server() as (r, w):
                await server.run(r, w, server.create_initialization_options())

        anyio.run(main)
