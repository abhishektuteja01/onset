"""The one place that opens the answers file. Only eval code imports this module.

Rule 1 (CLAUDE.md): answers never reach a prompt, a tool, the MCP server or a folder an agent reads.
"""

import json


def answers_path(cfg, dataset=None):
    return cfg["paths"]["agent_tasks"] / f"{dataset or cfg['cases']['dataset']}.answers.jsonl"


def load_answers(cfg, dataset=None):
    """{case_id: {"service", "fault", "indicator", ...}}"""
    with open(answers_path(cfg, dataset)) as f:
        return {a["case_id"]: a for a in map(json.loads, f)}
