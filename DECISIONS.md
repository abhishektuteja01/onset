# Decisions

One entry per design choice. Newest last. An entry is never edited after the fact: a changed mind gets a new entry that names the one it replaces.

Status is one of **accepted** (in force), **planned** (agreed direction, not built yet), or **replaced by D-NNN**.

```
## D-NNN: title
- Date · status
- Decision: what we chose
- Why: one line
- Instead of: what we turned down
- Evidence: file, run or link (when there is one)
```

## D-001: The problem is on-call root-cause analysis for microservices
- 2026-11-23 · accepted
- Decision: build an agent that finds the root-cause service and fault type of an outage from an alert and telemetry.
- Why: AI SRE agents became real products in 2026, and answers can be checked by code, which makes evals and RL possible.
- Instead of: a spreadsheet-audit agent (weak headline), a memory-deletion environment, an MCP gateway red team, another RAG project.

## D-002: RCAEval is the benchmark, starting with RE2-OB
- 2026-11-23 · accepted
- Decision: use RCAEval (MIT), starting with RE2 Online Boutique (90 cases), then RE2 Sock Shop and Train Ticket.
- Why: 735 labelled incidents with metrics, logs and traces, plus tools and an MCP server to compare against.
- Instead of: live-cluster benchmarks such as AIOpsLab and ITBench, which are slower and costlier to run many times for RL.

## D-003: On-call mode hides the fault start and crops the window
- 2026-11-23 · accepted
- Decision: on-call views drop `inject_time` and `standard_window` and cut telemetry to [alert − 8..10 min, alert + 0.5..2 min].
- Why: the fault start sits at the exact middle of the metrics file in 88 of 90 cases, so dropping the fields alone still leaks it.
- Instead of: deleting the fields only, or shifting the onset by a fixed offset.
- Evidence: `pilot/leak_audit.py`, `agent_tasks/re2-ob.leak_audit.csv`.

## D-004: One candidate list for every case
- 2026-11-23 · accepted
- Decision: every view uses the union of all cases' candidate services and indicators.
- Why: per-case lists hold 59 to 67 of 76 indicators and differ with the case, which can hint at the answer.
- Instead of: RCAEval's per-case lists.

## D-005: Alerts come from a user-facing rule, else a detector that names no service
- 2026-11-24 · accepted (detector to build in phase 1)
- Decision: a Prometheus-style rule on frontend p90 latency and error rate pages first. When it never fires, a system-wide anomaly detector pages without naming a service, at a time taken from the data. Results are reported for the two groups apart.
- Why: cpu, disk and socket faults move frontend latency only 1.06–1.21x, so users feel nothing, and the pilot's fallback page fired at a random delay.
- Instead of: per-service resource alerts (they name the answer), or dropping quiet faults (loses half the fault types).
- Evidence: `views/oncall-re2-ob.alerts.csv`; PROJECT.md section 7.

## D-006: Claude runs through `claude -p` with a clean setup
- 2026-11-23 · accepted
- Decision: one `claude -p` process per case, with `--setting-sources ""`, `--tools ""`, `--strict-mcp-config` and `--allowedTools mcp__rcaeval`, in an empty temp folder.
- Why: uses the subscription with no API key, and a positive control showed `--setting-sources ""` keeps the global CLAUDE.md out.
- Instead of: RCAEval's `--bare` preset (needs `ANTHROPIC_API_KEY`), or running cases inside this session (shared context).
- Evidence: `pilot/run_pilot.py` (`claude_cmd`).

## D-007: Go ahead after the 1-day check
- 2026-11-24 · accepted
- Decision: build the full project.
- Why: on 20 cases, hiding the fault start drops Opus from 1.00 to 0.80 and Haiku from 1.00 to 0.70, and base Qwen3-4B already scores 0.60 with tools.
- Evidence: `pilot/RESULTS.md`; PROJECT.md section 7.

## D-008: Baselines are BARO, a no-telemetry prior and RCAEval's reference agent
- 2026-11-24 · accepted
- Decision: every results table includes these three next to the frontier models.
- Why: they show what statistics, guessing from the 5-service pattern, and a plain tool loop already get.
- Instead of: comparing only against other LLMs.

## D-009: The small model is Qwen3-4B-Instruct-2507 with LoRA
- 2026-11-23 · planned (confirm with phase 2 baselines)
- Decision: train Qwen3-4B-Instruct-2507 with LoRA adapters.
- Why: fits one H200 for GRPO with vLLM rollouts, calls tools out of the box, and leaves room to improve (0.80 oracle, 0.60 on-call).
- Instead of: 7–8B models (slower RL on one GPU), or full fine-tuning.

## D-010: Training is SFT first, then GRPO with an evidence-gated reward
- 2026-11-23 · planned
- Decision: SFT on correct, supported Opus and Haiku runs from training cases, then GRPO with TRL's `environment_factory`.
- Why: SFT stops RL from starting on broken runs, and gating the reward on evidence stops lucky guesses from scoring.
- Instead of: RL from scratch, or DPO on preference pairs.

## D-011: Serve on Explorer with vLLM 0.13.0 (cu128)
- 2026-11-23 · accepted
- Decision: pin `vllm==0.13.0` with `--torch-backend=cu128`, installed on the node's `/tmp` inside each job.
- Why: the driver is CUDA 12.8, so newer vLLM wheels fail, and the shared scratch disk is too slow for installs.
- Evidence: `cluster/serve_qwen.sbatch`.

## D-012: The app uses LangGraph; training uses a plain loop
- 2026-11-23 · planned
- Decision: the on-call app is a LangGraph graph over the same MCP tools; training and evals keep a framework-free loop.
- Why: LangGraph is a common production agent framework, and keeping it out of training keeps the environment simple.
- Instead of: LangGraph everywhere, or no framework at all.

## D-013: Project name is Onset
- 2026-11-24 · accepted
- Decision: repo and project are called Onset.
- Why: the project is about the one thing the agent is not told: when the fault began.

## D-014: RCAEval is a pinned, editable clone under `third_party/`
- 2026-11-24 · accepted
- Decision: `third_party/RCAEval` at commit 3c3e25f (v1.12.3), installed by `uv sync` as an editable path dependency, not committed.
- Why: our toolkit subclasses its internals, so a fixed commit keeps results reproducible.
- Instead of: the PyPI release, or vendoring the code into this repo.
