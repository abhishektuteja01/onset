# Onset

An AI on-call agent that finds the root cause of a microservice outage, starting from an alert, the way real on-call works.

**Status:** early build. The 1-day check is done; the numbers below come from 20 cases, one run each.

## The problem

When a service breaks, the failure spreads, and many services look sick at once. The on-call engineer gets a page and has to find the one service that started it.

Public benchmarks for this task tell the agent the exact second the fault began. In RCAEval, the fault start sits at the exact middle of the telemetry file in 88 of 90 cases, so it leaks even when the field is removed. A real on-call engineer knows only when the page arrived.

## What Onset does

- **On-call mode.** The agent gets a page from a Prometheus-style alert rule and telemetry cut to the minutes around it. It is never told the fault start. When users feel nothing, a detector pages without naming any service.
- **Tools over MCP.** Metrics, logs, traces, a call graph and anomaly rankings, with a movable "before vs after" point so the agent can work out when things changed.
- **Strict grading.** An answer counts as supported only if the agent looked at the root service's own evidence before answering.
- **A small trained model.** Qwen3-4B, fine-tuned on good investigations and then trained with reinforcement learning (GRPO) in the same environment.
- **An on-call app.** A LangGraph agent with OpenTelemetry tracing and an eval gate in CI.

## First results

Share of cases where the top answer names the right service (svc@1). RE2 Online Boutique, 20 cases, one run each:

| Model | Fault start given | On-call mode | Cost per case |
|---|---|---|---|
| Claude Opus 5.5 | 1.00 | 0.80 | $0.130 |
| Claude Haiku 5.5 | 1.00 | 0.70 | $0.005 |
| Qwen3-4B (base, not trained yet) | 0.80 | 0.60 | local GPU |
| Claude Sonnet 5.5 | 0.45 | 0.50 | $0.038 |
| BARO (statistics, no LLM) | 0.15 | 0.35 | – |

Hiding the fault start costs even Opus 20 points. Costs are API-equivalent prices for the on-call runs.

## Stack

Python, uv · RCAEval · MCP · Claude Code (`claude -p`) · vLLM · Qwen3-4B · TRL (SFT, GRPO), LoRA · LangGraph · OpenTelemetry, Langfuse · DuckDB · Slurm on H200 GPUs

## Run it

```bash
git clone https://github.com/phamquiluan/RCAEval third_party/RCAEval
git -C third_party/RCAEval checkout 3c3e25f
uv sync
uv run rcaeval-agent export --dataset re2-ob --out agent_tasks
uv run onset views
uv run onset audit
uv run onset run --models haiku
uv run onset score
```

## Use it in Claude Code or Claude Desktop

Works without any download: four small demo incidents are built in. Your own dev views show up too once they are built.
You need the RCAEval clone and `uv sync` from above, then, from the repo folder:

```bash
claude mcp add --scope user onset -- "$(which uv)" run --directory "$PWD" onset mcp
```

For Claude Desktop, quit the app, add this to `claude_desktop_config.json` with your own full paths (keep what is already there), then open it again. On a Mac the file is in `~/Library/Application Support/Claude/`, on Windows in `%APPDATA%\Claude\`:

```json
{"mcpServers": {"onset": {
  "command": "/full/path/to/uv",
  "args": ["run", "--directory", "/full/path/to/onset", "onset", "mcp"]
}}}
```

Then ask: "Investigate fake-1 with onset." The Claude model in your chat does the thinking. After it submits, the server says whether the evidence it looked at backs its pick; it cannot say whether the pick is right. This is a demo: the results on this page come from a locked-down setup, not from normal chats.

## More

- [PROJECT.md](PROJECT.md): how it works, full results, build plan, related work
- [DECISIONS.md](DECISIONS.md): the main design choices and why

Built on [RCAEval](https://github.com/phamquiluan/RCAEval) (MIT).
