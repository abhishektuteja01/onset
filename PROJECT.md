# Onset: project guide

Onset is an AI agent that finds the root cause of an outage in a microservice system. It is tested the way on-call really works: it starts from an alert and is never told the exact second the fault began.

This file explains what the project is, how each part works, what we have measured so far, and what comes next. The design choices that matter, and why, are in `DECISIONS.md`.

## Status and next step

- **Done:** step 14: `onset app` runs a page through a LangGraph graph (3 parallel runs, extra runs on a split vote, evidence check on the pick, human approval) and writes an incident note (section 4.7, D-020). Smoke run with Haiku on re2-ob-0001: 3 of 3 agree, right service, about $0.016; the GRPO 9B on Explorer (job 12861838) gave the same root cause and evidence, 3 of 3.
- **Next:** step 15. The CI gate is done and green on GitHub (section 4.8, D-021). The installable MCP server is done and checked in Claude Code and Claude Desktop (section 4.3, D-022). Tracing works in Langfuse with Claude and the 9B (section 4.7, D-023). The one-command MCP install is built (D-024); when the repo goes public, upload `runs/case_zips/` to a GitHub release named `cases-v1` and try the README install.
- **Open issues:**
  - The repo goes public after step 16. Until then a red gate only warns (GitHub blocks merges on private repos only with a paid plan). Before going public: check the git history for private details and RCAEval's data licence for `tests/replay/`, then require the `gate` check on `main`.
  - BARO's score swings with small window changes (its on-call and wide-delay totals match, but only 11 of 19 cases agree), so a single BARO number on 20 cases says little.
  - `onset views --modes widedelay` alone overwrites `oncall-<ds>.alerts.csv` with only the wide-delay column; build wide delay together with on-call.
  - Early false alarms are skipped, not shown (D-005). On OB the rebuild counted 2 early detector firings; on TT test the detector fired before the fault in 76 of 90 cases (68 services). Real on-call shows them; try that later.
  - Evidence check v2: count callers' spans to the root (a delay shows there, not on the root's own spans), and set a minimum request count for trace rows (some p90s rest on 19 requests).
  - Evidence check v1 on TT: 4 of 10 hand-check runs labelled (`runs/handcheck_tt/`, 3 of 4 agree on first reading, 4 of 4 on review); the "backed" share on TT stays provisional until all 10 are labelled.
  - Label audit (2026-12-23) of the 5 test cases Opus and Haiku missed in every on-call run: all 5 labels are right (the injected service shows the fault from 20–30 s after injection). Causes: (a) `rank_anomalies`' baseline ends 180 s before the pivot, which on-call is the alert, so a late page puts post-fault data in the baseline and a short burst near the alert tops the ranking (re2-tt-0010, -0058, -0068); (b) 4 of 147 on-call test views start after the fault (alert 600–660 s late: re2-ob-0082, re2-ss-0013, re2-ss-0023, re2-tt-0085), so no agent sees the service healthy; (c) short periodic CPU bursts (TT `ts-route-service` in 19 of 90 oracle windows, plus food, food-map, shipping) fool agents. Any fix changes the test views or tools, so every baseline re-runs (rule 5).
  - The 20-turn limit counts turns, not calls (forced in 63% of gpt-oss step 8 test runs); on dev it was never the main cause of a failure (section 7.5).

## Contents

1. [The idea in one minute](#1-the-idea-in-one-minute)
2. [What on-call looks like](#2-what-on-call-looks-like)
3. [The flaw in today's tests](#3-the-flaw-in-todays-tests)
4. [How Onset is built](#4-how-onset-is-built)
5. [One case, start to finish](#5-one-case-start-to-finish)
6. [How results are measured](#6-how-results-are-measured)
7. [What the 1-day check found](#7-what-the-1-day-check-found)
8. [Build plan](#8-build-plan)
9. [Repo map](#9-repo-map)
10. [Running it](#10-running-it)
11. [Compute](#11-compute)
12. [Risks](#12-risks)
13. [Open questions](#13-open-questions)
14. [Related work](#14-related-work)
15. [Words used here](#15-words-used-here)

## 1. The idea in one minute

Most companies run their software as many small services that call each other. When one service breaks, the failure spreads to the services that depend on it, and many of them look sick at once. The on-call engineer has to find the one that started it. In 2026 the big cloud and monitoring vendors shipped AI agents that do this job, often called "AI SRE agents".

The public benchmarks used to test these agents tell the agent exactly when the fault started. Real on-call never gets that. It gets a page from a monitoring rule a few minutes later. The page says what users feel, not where the problem is.

Onset does four things:

1. **A fair test.** It turns a public benchmark, RCAEval, into "on-call mode". The agent gets an alert from a realistic monitoring rule and a slice of telemetry around it, but not the fault start.
2. **A strict grade.** An answer counts as correct when it names the right service. It counts as *supported* only when the agent actually looked at that service's own evidence before answering.
3. **A small model that learns the job.** We train a small open model (Qwen3.5-9B, picked in step 7) in the same environment. It first copies good investigations, then improves with reinforcement learning. The question is how close a cheap local model can get to frontier models.
4. **A working app.** The trained agent ships as an on-call app with tracing, and every change has to pass an eval gate in CI.

## 2. What on-call looks like

Take an online shop at 3 a.m. Customers can still browse, but checkout is slow. A monitoring rule notices that the website's 90th-percentile response time has been three times its normal level for a minute. It pages the on-call engineer:

> [FIRING] frontend p90 latency 3.3x baseline for 1m

The engineer does not know what broke or when it broke. They open three kinds of data:

- **Metrics:** numbers over time for each service, such as CPU use, memory, disk activity and response time.
- **Logs:** text lines the services write, such as error messages.
- **Traces:** the path of single requests through the services, with the time spent in each one.

They look for the service that changed first and check that service's own data. They follow the call graph (which service calls which) to tell the cause apart from services that only feel its effects. Then they decide. The decision is the root cause: a service, such as `checkoutservice`, and a kind of fault, such as `cpu`.

Onset's agent does the same work through tools.

## 3. The flaw in today's tests

RCAEval is a public benchmark for this task. It holds 735 recorded incidents from three demo systems. Each incident has one fault injected on purpose, so the true answer is known.

Each RE2 case holds 24 minutes of telemetry. Its task file gives the agent `inject_time`, the exact second the fault began, and a `standard_window` of 10 minutes on each side of it.

Deleting those two fields is not enough. Our leak audit (`onset/env/audit.py`, run over all 90 RE2-OB cases) found:

- **The fault start sits at the exact middle of the metrics file in 88 of 90 cases.** Anyone can find it by taking the midpoint of the file.
- **No log line names the fault-injection tool**, so the logs do not give it away.
- **Each case's list of allowed answer metrics is slightly different** (59 to 67 of 76 names). The differences follow the case, so they can hint at the answer.

So every agent tested on the published setup knows when to look. With the start time given, the job shrinks to comparing "before" against "after" one known second, and simple statistics can do much of that. Real on-call is harder: the agent has to work out *when* things changed as well as *where*.

## 4. How Onset is built

```
 RCAEval case: metrics, logs, traces  (+ answer, kept in a separate file)
        │
        ▼
 On-call environment ── alert rule or detector ──► page: time + text
        │   cuts telemetry to [alert - 8..10 min, alert + 0.5..2 min]
        ▼
 Tool server (MCP): describe_case, list_metrics, get_metric, rank_anomalies,
                    search_logs, trace_summary, call_graph, submit
        │
        ▼
 Agent: Claude, Qwen3.5-9B, later the LangGraph app ──► ranked root causes
        │
        ▼
 Scorer (the only part that reads the answer) + evidence check
        │
        ├──► score tables, cost, latency, traces
        └──► reward for training the small model
```

### 4.1 Incident data

We use RCAEval (MIT licence). Three of its sets are relevant:

| Set | Cases | Telemetry | Fault types |
|---|---|---|---|
| RE1 | 375 | metrics only | cpu, mem, disk, delay, loss |
| RE2 | 270 | metrics, logs, traces | cpu, mem, disk, delay, loss, socket |
| RE3 | 90 | metrics, logs, traces | code-level faults |

Each set covers three demo systems: Online Boutique (OB), Sock Shop (SS) and Train Ticket (TT). We start with **RE2-OB**: 90 cases, made of 6 fault types × 5 services × 3 repeats.

Only 5 of the shop's services ever get a fault: `checkoutservice`, `currencyservice`, `emailservice`, `productcatalogservice` and `recommendationservice`. A model can learn that list and guess well without reading any telemetry. Section 12 covers how we handle that.

RCAEval's `rcaeval-agent export` writes a blind copy of each case (telemetry plus a task file) and keeps the answers in a separate file, `agent_tasks/re2-ob.answers.jsonl`. Each answer gives the service, the fault type and the metric that best shows the fault, such as `checkoutservice_cpu`.

### 4.2 The on-call environment

`onset/env/views.py` builds two views of each case, and writes each case's files cut to its window. Both use the same tools, the same prompt skeleton and the same candidate list. Only the time information differs.

| | Oracle mode (the published setup) | On-call mode (Onset) |
|---|---|---|
| What the agent is told | the exact fault start | the alert time and alert text |
| Telemetry it can see | fault start ± 10 min | from 8–10 min before the alert to 0.5–2 min after it |
| Default comparison point (the pivot) | the fault start | the alert time |

**The pivot.** Most tools compare "before" against "after" a point in time. In on-call mode that point defaults to the alert, which comes minutes after the real start. The agent can move it (`pivot=<unix seconds>`) to test when a series really changed. This is where the skill shows: a good agent finds the true start, a weak one compares around the wrong time.

**How the alert is made.** The rule is written like a standard Prometheus alert:

- It watches two signals users feel: the website's p90 response time and its error rate.
- It learns "normal" from the first 5 minutes of the file, which are all before the fault.
- Every 60 seconds it checks whether the last minute's average is above the normal mean plus 3 standard deviations. The 60-second grid starts at a random offset, so it never lines up with the fault.
- It fires after two checks in a row (a "for: 1m" rule), then adds 30 seconds, the default Alertmanager grouping delay.

**When users feel nothing.** Some faults barely move the website's response time. In the pilot, frontend p90 latency after the fault, relative to before, was:

| Fault | cpu | disk | socket | delay | mem | loss |
|---|---|---|---|---|---|---|
| Latency vs normal | 1.18x | 1.21x | 1.06x | 3.28x | 6.63x | 14.0x |

For those quiet faults the user-facing rule often never fires. A system-wide anomaly detector pages instead: "[FIRING] anomaly detector: unusual behaviour in the system". It names no service, so it gives nothing away. Real tools send pages like this one. It fires when at least two services each have a metric more than 3 sd from its first-5-minute normal for a minute. If it never fires either, the case has no page and is left out of on-call scoring (D-005). Results are always reported for the two groups apart: "users felt it" and "detector page".

**Other rules the environment keeps:**

- One candidate list for every case: the union of all cases' lists, so the list carries no hint.
- An alert never fires in the last minute of the file, so the agent always has at least some data after the page.
- An alert that would fire before the fault is a false alarm. For now these are skipped and counted, and the first firing after the fault is used (open question 4).
- The task file in each view has `inject_time` and `standard_window` removed.

### 4.3 The tool server (MCP)

`onset/tools/mcp_server.py` is an MCP server over one case. It offers RCAEval's tool set, changed in three ways: the telemetry is cut to the case's window, "inject time" is replaced by a movable pivot, and the case overview shows the alert instead of the fault start.

| Tool | What it returns |
|---|---|
| `describe_case` | the system, what is known about timing, the telemetry window, the data available and the candidate services |
| `list_metrics` | metric names, for all services or for one |
| `get_metric` | one metric over time, with its mean and max before and after the pivot |
| `rank_anomalies` | series ranked by how far they moved after the pivot (a BARO-style robust z-score), for metrics, logs, trace latency or trace errors |
| `search_logs` | log lines matching a pattern, grouped by message, with counts before and after the pivot |
| `trace_summary` | per service and operation: requests, errors and p50/p90 latency before and after the pivot |
| `call_graph` | which service calls which, with call counts |
| `submit` | the final answer: 5 to 10 candidates, most likely first. Ends the case. |

Every agent uses this one server: Claude through Claude Code now, and the LangGraph app later. Qwen uses the same toolkit through a plain Python loop. Each run saves every call (`calls.jsonl`) and every full result (`results.jsonl`). That record is what the evidence check and the error analysis read.

`onset mcp` (`onset/tools/mcp_app.py`, D-022) is a second server for people to install in Claude Code or Claude Desktop. The chat picks the case, from four fake demo incidents and the dev on-call views, and a submit also gets the evidence check's verdict. Eval runs never use it. It installs with one `uvx` command and no clone (D-024): real cases missing on the machine are downloaded from a GitHub release and checked against `configs/cases.json`.

The server builds on RCAEval's tools and is not new in itself. What Onset adds is the time handling: the window, the pivot and the alert.

### 4.4 The agents we test

| Agent | What it is | Why it is here |
|---|---|---|
| BARO | a statistical ranker, no language model | the floor: what plain statistics get |
| No-telemetry prior (phase 2) | guesses from the train split's root-cause counts, no telemetry | measures how much the "only 5 services" pattern gives away |
| Claude Haiku 5.5, Sonnet 5.5, Opus 5.5 | frontier models through `claude -p` | Opus is the ceiling; Haiku is the cheap frontier option |
| Qwen3.5-9B, base | open model on vLLM, thinking off | the starting point for training |
| gpt-oss-120b, Qwen3.5-35B-A3B | larger open MoE models on vLLM, on-call only | how far a bigger untrained open model gets |
| Qwen3.5-9B, trained (phase 3) | SFT, then GRPO | the model we build |

Every local model runs RCAEval's reference loop (its tools and prompt, adapted for on-call, plus three fixes; D-007), so the reference agent has no row of its own.

**How Claude runs without outside help.** Each case is its own `claude -p` process in an empty temp folder:

- `--setting-sources ""` loads no user settings and no CLAUDE.md. We checked this with a positive control: without the flag, the agent quoted the global CLAUDE.md; with it, it could not.
- `--tools ""` turns off every built-in tool, so the agent cannot read files or run commands.
- `--strict-mcp-config` and `--allowedTools mcp__rcaeval` allow only this case's MCP server.
- `--output-format json` returns the token counts and an API-equivalent cost. Runs use the Claude subscription, so nobody is charged that cost; it is reported to compare models.

### 4.5 Scoring and the evidence check

The scorer is the only code that opens the answers file. It reads each run's submitted ranking and computes the metrics in section 6.

A correct name is not enough on its own. A model can name the right service by luck, or by learning the 5-service pattern. So each answer also gets an evidence check: **an answer is supported only if, before submitting, the run looked at the root service's own evidence (its metrics, logs or traces), and that evidence shows a change.**

`onset/eval/evidence.py` reads the saved tool results (`results.jsonl`), so it needs no new model runs (D-013):

- `get_metric` on a root metric counts when the returned series shows a step or spike of at least 5 sd of its quiet part, wherever the pivot was. The agent sees the whole series, so the check does too.
- `trace_summary` rows for the root count when p90 latency or error rate moves 1.5x up or down across the run's pivot.
- A ranked list (`rank_anomalies`) is not a look at the root, and log groups are too noisy to count in v1.

It agreed with a blind hand check on 9 of 10 pilot runs.

### 4.6 Training the small model (phase 3)

The goal is close to Haiku-level quality from a model that runs on one GPU at a small cost per case.

**Step 1: supervised fine-tuning (SFT).** Opus and Haiku investigate training cases only. We keep the runs that are both correct and supported, and fine-tune Qwen3.5-9B with LoRA to imitate them. This teaches the routine and the tool-call format. Without it, reinforcement learning starts from too many broken runs.

**Step 2: reinforcement learning (GRPO).** For each training case, the model runs a group of investigations, for example 8. Each run gets a reward, and the model is pushed toward the runs that scored above their group's average. vLLM generates the runs, and TRL's GRPO trainer runs the tools through its environment hook (`environment_factory`).

**Reward, first draft (to be tuned):**

- most of the credit for the right root service at rank 1, partial credit for the top 3;
- a bonus for the right fault type (the indicator);
- full credit only when the answer is supported;
- a small cost for tool calls past a budget;
- nothing for no submission or a broken one.

Listing every service does not help, because the top rank carries most of the credit.

Each training case can be replayed with a new alert offset and a new window, so one case yields many different practice runs. Test cases are never used for training.

Reward hacking is when the model finds a way to score without doing the job. Every training eval includes reading a sample of runs by hand to catch it.

### 4.7 The on-call app (phase 4)

A LangGraph app (`onset app`, D-020) runs the agent as a product. It takes a page (an on-call case folder) and starts 3 investigations in parallel. Each is one run of the same loop, tools and prompt the model was tested with, so the test score holds. A verify step takes the runs' most common top service and checks that service's own data with evidence check v1's rule. If the runs disagree or the data shows no change, 2 more runs go out. Then it writes an incident note: root cause, evidence lines computed from tool results, confidence (the dev accuracy of runs with the same agreement and check result) and a next step from a table in the config. The graph pauses for a human to approve the note, and a SQLite checkpointer lets a stopped run resume.

The model is a setting (`[app] model`): the trained Qwen on vLLM, or Claude. Every run is traced (`onset/trace.py`, D-023): OpenTelemetry spans for each graph step, model call and tool call, with time, tokens and cost, saved to `runs/app/<thread>/trace.jsonl` and then sent to Langfuse. The 9B's cost is an estimate from GPU time; a Claude run shows as one block with its totals. To turn sending on, put two lines in `.env.tracing` at the repo root (git-ignored):

```
OTEL_EXPORTER_OTLP_ENDPOINT=https://us.cloud.langfuse.com/api/public/otel
OTEL_EXPORTER_OTLP_HEADERS="Authorization=Bearer sk-lf-...,langfuse-project-id=...,x-langfuse-ingestion-version=4"
```

Training uses a plain loop instead of LangGraph, so the environment does not depend on any agent framework.

### 4.8 The eval gate (phase 4)

On every push to `main` and every pull request, GitHub Actions (`.github/workflows/gate.yml`) runs the tests and `onset gate` (D-021). It needs no model, no secrets and no RCAEval data. Three checks:

- **Leaks:** builds views of four fake incidents with the real view code and runs the leak audit on them.
- **Replay:** re-grades 171 saved dev runs of the GRPO 9B (`tests/replay/runs.json.gz`). Any changed grade fails, up or down.
- **Exam:** compares what the model sees on the fake incidents (prompts, tool list, tool results) with `tests/replay/exam.json`.

After an intended scoring change, run `onset gate --update`. After an intended prompt or tool change, re-run the baselines, then `onset gate --pack`. The gate cannot say whether a new prompt is better: full model evals run on demand. The audits of the real views and split run on the laptop. All results go to a DuckDB file, so each table in the write-up comes from one query.

## 5. One case, start to finish

This is a real pilot case, `re2-ob-0011`. (The step 2 detector never fires on it, since only `checkoutservice` moves, so it now has no on-call page.)

1. **The fault (hidden).** At 1708475361, a CPU hog started on `checkoutservice`.
2. **The page.** Website latency barely moved, so the user-facing rule never fired. The detector paged 149 seconds after the fault: "[FIRING] anomaly detector: unusual behaviour in the system".
3. **What the agent got.** The alert time (1708475510) and telemetry from 1708474918 to 1708475570: about 11 minutes, ending 60 seconds after the page. Nothing about the fault start.
4. **The investigation (Opus, 10 tool calls).** It read the overview, then ranked anomalies in all four kinds of data around the alert time. It pulled `checkoutservice_cpu` and `redis_diskio`, the two strongest suspects. It moved the pivot to 1708475375, which is where checkoutservice's CPU jumped and 14 seconds after the true start. It re-ranked metrics and read the trace summary around that time, then submitted.
5. **The answer.** `checkoutservice_cpu` first. Its reasoning: "checkoutservice CPU jumped from about 0.3 to a flat 20 (it hit a ceiling) at about 1708475375 ... redis_diskio shows the same periodic bursts before the fault too, so it is background noise."
6. **The grade.** Right service at rank 1, right fault type, and the root's own metric was inspected before submitting, so the answer counts as supported.

`redis_diskio` is a decoy: it spikes in most cases whatever the fault is. Here Opus checked it and set it aside. Sonnet often did not (section 7).

## 6. How results are measured

| Metric | Meaning |
|---|---|
| svc@1 | the top-ranked service is the root service (RCAEval calls this AC@1) |
| svc@3 | the root service is in the top 3 services |
| ind@1 | the top entry is the exact service and fault metric, such as `checkoutservice_cpu` |
| Avg@5 | the mean of AC@1 to AC@5, RCAEval's headline number (from phase 2) |
| Supported | the share of correct answers that pass the evidence check |
| Cost | API-equivalent dollars per case for Claude; GPU time per case for local models |
| Time, tool calls, tokens | per case |

**Reporting rules:**

- Every number states n (cases), the number of runs, and the cost.
- From phase 2 on: three runs per setting, with 95% bootstrap confidence intervals.
- Results are split by alert type ("users felt it" vs "detector page") and by fault type.
- When the environment, prompt or tools change, every baseline re-runs on the same cases before any comparison.

## 7. What the 1-day check found

The setup: 20 RE2-OB cases chosen to cover every fault type and spread over services, one run each. Claude Code (`claude -p`) ran the Claude models. Qwen3-4B (base) ran on vLLM 0.13 on an Explorer H200 through RCAEval's reference loop, with at most 20 steps.

| Model | Oracle svc@1 | On-call svc@1 | On-call svc@3 | On-call tool calls | On-call $/case |
|---|---|---|---|---|---|
| Opus 5.5 | 1.00 | 0.80 | 0.80 | 11.2 | 0.130 |
| Haiku 5.5 | 1.00 | 0.70 | 0.85 | 17.5 | 0.005 |
| Qwen3-4B (base) | 0.80 | 0.60 | 0.65 | 12.0 | local |
| Sonnet 5.5 | 0.45 | 0.50 | 0.65 | 6.2 | 0.038 |
| BARO | 0.15 | 0.35 | 0.65 | – | – |

What we learned:

- **On-call mode is harder, and the task is not solved.** Opus drops from 1.00 to 0.80 and Haiku from 1.00 to 0.70 once the fault start is hidden.
- **Naming the fault type is hard even with the start time.** Oracle ind@1 is only 0.55 (Haiku) and 0.60 (Opus).
- **Strong agents move the pivot.** Opus moved it 1.4 times per on-call case and Haiku 0.4; Sonnet never did. Qwen passed a pivot in most calls (8.6 per case, even in oracle mode), so its count says little.
- **Correct is not the same as supported.** Every correct on-call answer from Haiku, Opus and Qwen inspected the root service first. 5 of Sonnet's 10 correct on-call answers did not.
- **Sonnet was lazy.** It made about 5 calls per case and ranked a `redis` series first in 11 of 20 oracle cases and 5 of 20 on-call cases, even though the prompt warns about noisy series. That explains most of its low oracle score.
- **The base 4B model already uses tools well enough to train.** 0.80 oracle and 0.60 on-call leaves room to improve.
- **Alerts:** the user-facing rule fired for 11 of 20 cases; the detector paged for the other 9. Median alert delay: 166 seconds.

| Fault | cpu | delay | disk | loss | mem | socket |
|---|---|---|---|---|---|---|
| User-facing rule fired | 1 of 4 | 3 of 4 | 2 of 3 | 2 of 3 | 3 of 3 | 0 of 3 |

Not settled yet:

- n = 20 with one run each, so every number has a wide error bar.
- The drop has two possible causes mixed together: not knowing the start, and seeing less data after it (median about 4 minutes instead of 10). Phase 1 adds a third arm, the exact start with the on-call window, to separate them.
- BARO scores higher in on-call mode (0.35) than in oracle mode (0.15). We do not know why yet.
- The detector page's timing was random in the pilot.

### 7.1 Step 3: what causes the on-call drop

Same 18 RE2-OB cases in every column (`re2-ob-0021` dropped: its start falls outside its on-call window), one run each, service AC@1. 112 Claude runs, about $7.80 API-equivalent (Opus $7.50, Haiku $0.30).

| Model | Oracle | Exact start, on-call window | On-call | Wide delay (1–8 min) |
|---|---|---|---|---|
| Opus 5.5 | 1.00 | 1.00 | 0.94 | 0.94 |
| Haiku 5.5 | 1.00 | 1.00 | 0.78 | 0.61 |
| BARO | 0.17 | 0.28 | 0.33 | 0.33 |

- **Less data costs nothing.** Exact matches oracle, so the on-call drop comes from the hidden start.
- **Opus finds the start from the data.** In wide delay its last pivot landed a median 36 s from the true start and 138 s from the fixed guess "alert − median delay" (13 of 19 cases moved the pivot).
- **Haiku does not look for the start.** It moved the pivot in 2 of 19 cases, so it compares around the alert; a later page hurts it, most in the cases users felt (0.90 → 0.60).
- One case is 5.6 points; one run each. Treat the Haiku drop as likely, not settled.

### 7.2 Step 4: leak audit on all three systems

| | RE2-OB | RE2-SS | RE2-TT |
|---|---|---|---|
| Cases | 90 | 90 | 90 |
| Faulted services | 5 | 5 (a different 5) | 5 (a different 5) |
| Candidate services per case | 12 | 11 | 68 |
| Traces | yes | none | yes |
| Fault at the file's exact middle (metrics) | 88 of 90 | 90 of 90 | 90 of 90 |
| Cases where the root service misses an indicator in its own list | 41 | 60 | 53 |
| Log lines naming a fault tool | 0 | 0 | 0 |

- The audit's word match was loose: "fault" matched inside `DefaultResponseErrorHandler`. With whole-word matching, the leftovers are Spring start-up lines and one JWT token, none of them a leak.
- RE2-TT's log and trace checks ran from the zip with a one-off script; its logs and traces also put the fault at the middle (median 0.50).
- Each system faults a different 5 services, so the "only 5 services" guess does not carry from one system to another.

### 7.3 Step 7: small-model bake-off

Dev split only. On-call: 57 cases (3 have no page), 3 runs; oracle: 60 cases, 3 runs; thinking rows 1 run. Service AC@1. vLLM 0.32 on one H200 each, about 2.5 GPU-hours in all, no Claude usage.

| Model | On-call AC@1 | AC@1 per run | On-call AC@3 | Oracle AC@1 | Correct answers supported | Sec/run |
|---|---|---|---|---|---|---|
| Qwen3.5-9B | 0.50 | 0.51 / 0.49 / 0.51 | 0.73 | 0.71 | 100% | 32 |
| Qwen3-4B-Instruct-2507 | 0.43 | 0.40 / 0.47 / 0.40 | 0.50 | 0.48 | 81% | 5 |
| Gemma 4 E4B | 0.37 | 0.40 / 0.40 / 0.30 | 0.52 | 0.49 | 84% | 9 |
| Qwen3.5-4B (1 run) | 0.35 | – | 0.58 | – | 100% | 23 |
| Qwen3.5-9B, thinking (1 run) | 0.54 | – | 0.70 | – | 100% | 43 |

- **On-call AC@1 alone doesn't separate 9B from Qwen3-4B** (paired gap +0.08, 95% CI −0.05 to +0.21). Finding the start is hard for every small model.
- **9B reasons better once it looks in the right place:** AC@3 +0.23 [+0.14, +0.32], oracle AC@1 +0.23 [+0.08, +0.38], and every correct answer is backed by data.
- **Thinking barely helps** (+0.04 [−0.05, +0.14]) for 1.4× the time; Gemma's thinking hurt on 20 cases.
- "No answer" is rare (5 of 1,227 runs). The one read closely named the right area but used all 3 submits on names not in the candidate list (`frontendservice_latency`).

### 7.4 Step 8: Claude and the baselines on the test split

Test split: 150 cases (30 OB, 30 SS, 90 TT); 147 have a page, so on-call and wide delay use 147. On-call 3 runs per model, oracle and wide delay 1 run. Service AC@1; 95% CI by bootstrap over cases. 2,214 Claude runs, $143 API-equivalent (Opus $108, Sonnet $31, Haiku $5). 3 runs never called `submit` and count as wrong.

| Model | Oracle | On-call (3 runs) | On-call per run | Wide delay | On-call AC@3 | Calls | $/on-call run |
|---|---|---|---|---|---|---|---|
| Opus 5.5 | 0.99 | 0.83 [0.77, 0.88] | 0.84 / 0.83 / 0.81 | 0.78 | 0.87 | 11.7 | 0.151 |
| Haiku 5.5 | 0.97 | 0.72 [0.65, 0.78] | 0.74 / 0.71 / 0.69 | 0.65 | 0.78 | 20.6 | 0.007 |
| Sonnet 5.5 | 0.74 | 0.45 [0.37, 0.52] | 0.46 / 0.46 / 0.43 | 0.39 | 0.57 | 6.5 | 0.042 |
| Qwen3.5-9B (base, local) | 0.79 [0.73, 0.84] | 0.49 [0.41, 0.56] | 0.50 / 0.48 / 0.48 | 0.39 | 0.63 | 28.0 | 0 (GPU) |
| Qwen3.5-35B-A3B (MoE, local) | – | 0.51 [0.44, 0.58] | 0.49 / 0.54 / 0.49 | – | 0.66 | 28.2 | 0 (GPU) |
| gpt-oss-120b (MoE, local) | – | 0.48 [0.41, 0.55] | 0.50 / 0.51 / 0.44 | – | 0.61 | 18.8 | 0 (GPU) |
| BARO | 0.61 | 0.32 [0.24, 0.39] | – | 0.25 | 0.46 | – | – |
| No-telemetry prior | – | 0.08 [0.04, 0.13] | – | – | 0.24 | – | – |

On-call by system: Opus 0.85 / 0.92 / 0.79 (OB / SS / TT), Qwen3.5-9B 0.36 / 0.48 / 0.53, Qwen3.5-35B-A3B 0.44 / 0.41 / 0.56, gpt-oss-120b 0.42 / 0.36 / 0.54, Haiku 0.75 / 0.56 / 0.76, Sonnet 0.38 / 0.34 / 0.50, BARO 0.29 / 0.28 / 0.34, prior 0.21 / 0.14 / 0.02.

- **Hiding the start costs every agent, least for the strongest.** Paired, run 1: oracle → on-call is −0.14 [−0.20, −0.08] for Opus, −0.22 [−0.29, −0.16] Haiku, −0.29 [−0.39, −0.20] Sonnet, −0.30 [−0.39, −0.20] BARO.
- **A later page likely costs a little more** (on-call → wide delay −0.07 to −0.10 for every agent), but no interval clearly excludes zero.
- **The order is clear on-call** (paired, 3 runs): Opus − Haiku +0.11 [+0.06, +0.16], Haiku − Sonnet +0.27 [+0.20, +0.34], Sonnet − BARO +0.13 [+0.08, +0.18], BARO − prior +0.24 [+0.16, +0.33].
- **The 5-service pattern does not carry to TT:** the prior gets 0.21 / 0.14 on OB / SS from train counts and 0.02 on TT; Opus and Haiku hold up on TT.
- **A user-facing page fools shallow agents:** run 1 on-call, BARO 0.58 with a detector page vs 0.12 with a user-facing one, Sonnet 0.67 vs 0.29; Opus (0.88 vs 0.82) and Haiku (0.78 vs 0.71) barely change.
- **Qwen3.5-9B, the model to train, sits with Sonnet, well behind Haiku.** 3 runs in every arm (1,332 runs, 3.4 H200-hours, thinking off): on-call 0.49, Haiku − 9B +0.23 [+0.16, +0.30], 9B − Sonnet +0.04 [−0.02, +0.10], 9B − BARO +0.17 [+0.11, +0.22]. Hiding the start costs it −0.29 [−0.38, −0.20] (run 1), like Sonnet. 17 runs never submitted, all on TT (8 in wide delay stop after 2–3 calls); none overflowed its context.
- **Bigger open models do not beat the 9B.** On-call only, 3 runs each (882 runs, 2.3 H200-hours with setup; gpt-oss at medium reasoning effort, Qwen3.5-35B-A3B thinking off): 35B-A3B − 9B +0.02 [−0.03, +0.07], gpt-oss − 9B −0.00 [−0.05, +0.05], Haiku − gpt-oss +0.24 [+0.17, +0.30], Haiku − 35B-A3B +0.21 [+0.15, +0.27]. 35B-A3B − Sonnet +0.06 [+0.01, +0.11]; gpt-oss − Sonnet +0.03 [−0.02, +0.09]. 6 runs never submitted (4 gpt-oss, 2 35B-A3B), all because every forced submit named a metric that is not a candidate.
- **The 20-turn limit binds the local models.** It counts turns, not calls, and the forced submit came at the limit in 63% of gpt-oss runs (one call per turn, 18.8 calls), 53% of 9B runs and 20% of 35B-A3B runs (several calls per turn). Look at this in step 9.
- **Sonnet stays lazy:** 6.5 calls per case, and half its correct on-call answers skip the root's own data. Opus and Haiku back every correct answer. The evidence check is hand-checked on OB only so far (rule 6), so the "backed" share on TT is provisional.

### 7.5 Step 9: error analysis, tool and prompt fixes

Error analysis of the 256 failed on-call dev runs (Opus, Haiku, Sonnet, Qwen3.5-9B; 3 runs on 57 cases). One-cause-per-run agent labels failed a blind second labeller (9 of 30 agree), so failures were sorted by script facts instead, with two blind labellers only on the 53 runs that saw the fault in the root's data and still missed (agreement on causes: kappa 0.85–0.89 for "noise story" and "blamed a neighbour").

- **The metric ranking decided most outcomes.** With the root's fault metric in the ranking's top 5, Opus and Haiku scored 0.97; with it missing, 0.58 and 0.21. BARO-scored near-flat series (`redis_diskio`, `session-db_diskio`) scored 10k–40k and buried slow faults.
- **Per model:** Sonnet never pulled a root that was on screen in 57 runs; Haiku pulled the root but not the fault's metric in 27; the 9B saw the change and still ranked something else first in 39 (noise story 20, blamed a caller 12). The 20-turn limit was never the main cause.

Fixes (D-014): range-scaled ranking with a per-service list, p50-aware `trace_summary`, `before_pivot` key names. Same 57 dev cases, 3 runs, paired with the old runs (`<model>@v1`); 684 new runs, $26 API-equivalent, 0.8 H200-hours:

| Model | Old AC@1 | New AC@1 | New − old (paired) | AC@3 old → new | Calls old → new | Correct answers backed |
|---|---|---|---|---|---|---|
| Opus 5.5 | 0.88 | 0.96 [0.91, 1.00] | +0.09 [+0.04, +0.15] | 0.90 → 0.96 | 11.4 → 8.4 | 0.98 |
| Haiku 5.5 | 0.65 | 0.91 [0.84, 0.97] | +0.26 [+0.16, +0.36] | 0.72 → 0.93 | 19.6 → 17.8 | 1.00 |
| Sonnet 5.5 | 0.47 | 0.84 [0.75, 0.92] | +0.37 [+0.25, +0.50] | 0.61 → 0.90 | 6.3 → 5.3 | 0.31 |
| Qwen3.5-9B (base) | 0.50 | 0.80 [0.70, 0.89] | +0.30 [+0.19, +0.42] | 0.73 → 0.88 | 29.1 → 29.2 | 0.99 |
| New ranking alone (no LLM, offline) | 0.30 | 0.70 | – | – | – | – |

- **Every agent gains, weak ones most.** Caveat: dev also drove the error analysis, so part of the gain may not carry over; the test split decides. The settings were picked on train.
- **The ranking now does much of the work:** the ranking alone puts the root service first in 0.70 of cases. Sonnet's correct answers are backed by the root's own data in only 31%: it reads the answer off the ranking.

Then a prompt step before submit (D-015): check the top suspect's own data and cite the call. Same cases, 3 runs, paired with the tool-fix runs (`<model>@v2`); 684 runs, $27 API-equivalent:

| Model | AC@1 v2 → v3 | Paired AC@1 | Correct answers backed v2 → v3 | Correct and backed, paired |
|---|---|---|---|---|
| Opus 5.5 | 0.96 → 0.96 | +0.00 | 0.98 → 0.98 | −0.01 [−0.02, +0.00] |
| Haiku 5.5 | 0.91 → 0.92 | +0.01 [−0.02, +0.04] | 1.00 → 1.00 | +0.01 [−0.02, +0.04] |
| Sonnet 5.5 | 0.84 → 0.88 | +0.04 [−0.01, +0.08] | 0.31 → 0.80 | **+0.44 [+0.35, +0.55]** |
| Qwen3.5-9B (base) | 0.80 → 0.78 | −0.02 [−0.06, +0.02] | 0.99 → 0.99 | −0.02 [−0.06, +0.02] |

- **Concrete advice works where general advice did not.** The old prompt already said not to trust one ranking; Sonnet ignored it. A named check with a named tool moved Sonnet's backed share from 31% to 80%, and cost the others nothing.

**On the test split** (rule 5): every agent re-run with the D-014 tools and D-015 prompt, paired per case with its step 8 runs (`<model>@v1`). 147 on-call and wide-delay cases, 150 oracle; on-call 3 runs, oracle and wide delay 3 runs for the 9B and 1 for Claude. 4,428 runs, $147 API-equivalent (Opus $106, Sonnet $36, Haiku $5), 5.7 H200-hours. BARO and the prior are unchanged (0.32 and 0.08 on-call).

| Model | On-call old → new | On-call paired | Oracle old → new | Wide delay old → new | On-call AC@3 | On-call correct answers backed |
|---|---|---|---|---|---|---|
| Opus 5.5 | 0.83 → **0.92** [0.87, 0.95] | +0.09 [+0.05, +0.13] | 0.99 → 1.00 | 0.78 → 0.82 | 0.87 → 0.94 | 0.99 |
| Haiku 5.5 | 0.72 → **0.90** [0.85, 0.94] | +0.18 [+0.13, +0.24] | 0.97 → 0.97 | 0.65 → 0.86 | 0.78 → 0.93 | 1.00 |
| Sonnet 5.5 | 0.45 → **0.83** [0.77, 0.89] | +0.38 [+0.31, +0.46] | 0.74 → 0.93 | 0.39 → 0.66 | 0.57 → 0.88 | 0.56 → 0.86 |
| Qwen3.5-9B (base) | 0.49 → **0.77** [0.70, 0.83] | +0.28 [+0.21, +0.35] | 0.79 → 0.89 | 0.39 → 0.58 | 0.63 → 0.88 | 1.00 |
| gpt-oss-120b | 0.48 → **0.76** [0.70, 0.83] | +0.28 [+0.21, +0.36] | – | – | 0.61 → 0.88 | 0.93 |
| Qwen3.5-35B-A3B | 0.51 → **0.76** [0.69, 0.82] | +0.25 [+0.18, +0.32] | – | – | 0.66 → 0.87 | 1.00 |

- **The dev gains held on test,** cases nothing was tuned on. Every on-call gain's CI is above zero; the order matches dev.
- **The on-call drop mostly closed.** Oracle minus on-call is now 0.08 for Opus, 0.07 for Haiku and 0.12 for the 9B (was 0.16, 0.25 and 0.30). Wide delay still costs the weaker agents most (Sonnet 0.66, 9B 0.58).
- **Size no longer orders the open models:** the 9B, gpt-oss-120b and the 35B MoE tie at 0.76–0.77. The 9B trails Haiku by 0.13 on-call and 0.28 on wide delay: the gap training has to close. No-submits for the 9B fell from 17 to 11 of 1,332 runs.

### 7.6 Step 10: teacher runs and the thinking re-check

Haiku and Opus on the 57 paged train cases (D-016), on-call and wide delay, over view variants (seeds 0–3 for Haiku, 0–1 for Opus; a variant redraws the page phase, window and wide delay). 678 runs, $30 API-equivalent (Opus $27.6, Haiku $2.5), no failures.

| Teacher | Runs | On-call AC@1 | Wide delay AC@1 | Kept | Dropped |
|---|---|---|---|---|---|
| Haiku 5.5 | 452 | 0.93 | 0.93 | 419 | 32 wrong, 1 unsupported |
| Opus 5.5 | 226 | 0.95 | 0.97 | 216 | 9 wrong, 1 unsupported |

- **Every case has at least one kept run,** but not evenly: easy cases give 12, `re2-ob-0079` gives 1, and 6 cases give 6–8. Step 11 decides whether to cap or weight per case.
- **Kept runs take 3–12 turns (median 5);** none came near the student's 20-turn limit, because Claude makes several calls per turn. Haiku makes 17–18 calls a run, Opus 9.
- **Claude's thinking can't be used:** all 678 runs had thinking blocks, 663 empty and 15 short summaries.

**Thinking re-check** (Qwen3.5-9B, D-008), 57 on-call dev cases × 3 runs, paired with the thinking-off runs; 1 H200-hour: AC@1 0.78 → 0.78 (+0.00 [−0.05, +0.06]), AC@3 0.87 → 0.90 (+0.04 [+0.00, +0.08]), at 1.9× the time and output tokens. Thinking stays off.

### 7.7 Step 11: LoRA SFT of Qwen3.5-9B, judged on dev

Training (D-017): 411 transcripts from 52 train cases (at most 8 per case; 3 short cases topped up with 24 Haiku runs, $0.18), 40 from 5 held-out train cases for validation loss. LoRA r=16 on the language layers, 3 epochs, 34 min on one H200. Validation loss 0.595 (after 4 steps) → 0.352 → 0.320 → 0.314; epoch 3 kept.

Dev, 57 on-call cases × 3 runs each, paired with the base 9B's runs on the same cases (same tools, prompt and vLLM 0.32; adapter served with `--enable-lora`). About 1.5 H200-hours for the whole step, smoke tests included.

| | Base 9B | SFT 9B | Paired gap [95% CI, bootstrap over cases] |
|---|---|---|---|
| AC@1 | 0.78 | **0.88** | +0.11 [+0.05, +0.18]; 10 cases better, 0 worse |
| AC@1 per run | 0.77 / 0.77 / 0.79 | 0.89 / 0.86 / 0.89 | |
| AC@3 | 0.87 | 0.90 | +0.04 [+0.01, +0.08] |
| Fault type right (ind@1) | 0.44 | 0.61 | +0.17 [+0.09, +0.25] |
| Correct and supported | 0.77 | 0.87 | +0.10 [+0.05, +0.16] |
| Tool calls / run (median) | 25 | 9 | |
| Seconds / run (median) | 24 | 5 | |
| Output tokens / run (median) | 3,233 | 442 | |

- **SFT clearly beats the base on dev**, the step 11 bar. Most of the gain is on Online Boutique (0.68 → 0.87); Sock Shop was already high (0.88 → 0.89). 3 Sock Shop cases are wrong in every run for both models.
- **It investigates like the teachers, more briefly:** every run ranks anomalies before it looks at the root's data (0% go straight to the root, same as the base), and it reaches the root by call 4 instead of 6. A hand read of 11 runs: the reasoning cites real values from the tools. The misses are plausible confusions (a short CPU blip at `adservice`, `redis` disk I/O). The shortest runs check only 1–2 suspects before submitting, as Opus does.
- **Read with care:** every dev case has a twin in train, the same fault at the same service (D-012). So this gain is on seen systems and seen kinds of fault. Whether the skill carries over to a new system is measured only on Train Ticket in the test split (step 13).

### 7.8 Step 12: GRPO from the SFT adapter, judged on dev

Training (D-018): TRL 1.20 `GRPOTrainer` with colocated vLLM on one H200, continuing the SFT LoRA. Prompts are train views from seeds 8–15, kept only for the 45 (case, mode) pairs where 8 probe runs of the SFT adapter earned different rewards (69 of 114 pairs were already constant): 347 prompts over 32 cases. 200 steps × 8 prompts × 8 rollouts (12,800 rollouts), lr 5e-6, no KL. 13.4 H200-hours over 3 chained 8-hour jobs; about 16 H200-hours for the step with the probe, smoke tests and dev evals; $0 API.

Two setup bugs were found by the smoke runs and fixed before the real run: (1) TRL's default sequence-level importance-sampling correction, fed by a presence penalty that vLLM puts in its logprobs and the trainer does not, scaled the loss by ~0.006. Dropping the penalty from rollouts and correcting per token brought the vLLM-vs-trainer gap from 0.037 to 0.006 per token and the gradient norm from 0.0007 to ~0.18. (2) TRL's tool loop has no end, so the model kept calling `submit` after it was accepted; rollouts now end at the accepted submit, as eval does.

| Steps | Train reward | Calls / rollout | Tokens / rollout | Groups with one reward |
|---|---|---|---|---|
| 1–20 | 0.90 | 11.3 | 570 | 14% |
| 81–100 | 1.05 | 10.6 | 483 | 49% |
| 181–200 | 1.07 | 10.1 | 455 | 56% |

Validation reward (5 held-out train cases, 80 rollouts) was 1.10 at the start and stayed at 1.18–1.19 (max 1.2) from step 40: too easy to choose a checkpoint, so the final adapter is the one judged. Train reward stopped rising near step 120, as more than half the groups reached a single reward and stopped giving a gradient.

Dev, 57 on-call cases × 3 runs, paired with the SFT adapter's runs (same tools, prompt, vLLM 0.32 and eval sampling, presence penalty included):

| | Base 9B | SFT 9B | SFT + GRPO 9B | GRPO vs SFT [95% CI, bootstrap over cases] |
|---|---|---|---|---|
| AC@1 | 0.78 | 0.88 | **0.94** | +0.05 [+0.02, +0.10]; 6 cases better, 0 worse |
| AC@1 per run | 0.77 / 0.77 / 0.79 | 0.89 / 0.86 / 0.89 | 0.96 / 0.91 / 0.93 | |
| AC@3 | 0.87 | 0.90 | 0.94 | +0.04 [+0.01, +0.08] |
| Fault type right (ind@1) | 0.44 | 0.61 | 0.69 | +0.08 [+0.02, +0.14]; 12 better, 4 worse |
| Correct and supported | 0.77 | 0.87 | **0.94** | +0.06 [+0.02, +0.11] |
| Tool calls / run (median) | 25 | 9 | 8 | |
| Seconds / run (median) | 24 | 5 | 4 | |
| Output tokens / run (median) | 3,233 | 442 | 376 | |

- **GRPO beats SFT on dev**, the step 12 bar, and no case got worse. Against the base 9B the gain is +0.16 [+0.08, +0.25] AC@1. Most of it is again on Online Boutique (0.87 → 0.95); Sock Shop 0.89 → 0.92.
- **It learned to check more, not to guess:** every correct run is backed by evidence check v1 (1.00, from 0.99), and AC@3 now equals AC@1: when it misses, the root is not in its top 3 either, so it is not hedging with a long list. A hand read of the 18 runs on the 6 cases that changed: the 12 right ones open the culprit's own data and argue from timing or from traces (a caller's outbound spans slow while the callees' own spans stay flat); the 6 wrong ones pick a loud downstream symptom (`shipping_cpu`, `orders_error`).
- **Read with care:** dev shares (fault, service) cells with train (D-012), and GRPO trained on 32 of the train cases for about 4.6 passes. Transfer to a new system is the test split's question (step 13, Train Ticket).

### 7.9 Step 13: the final exam on the test split

The comparisons and the bar were committed before any test run of the trained models (`configs/compare_test.toml`, D-019); `uv run onset compare --plan configs/compare_test.toml` prints them all. Test split: 147 on-call and wide-delay cases, 150 oracle (30 OB, 30 SS, 90 TT); 3 runs per case in every arm for every model. New runs: SFT and SFT + GRPO 9B in all three arms (2,664 runs, 4.6 H200-hours with about 1.3 of vLLM setup, $0 API), and runs 2–3 of oracle and wide delay for Opus, Sonnet and Haiku (1,782 runs, $116 API-equivalent: Opus $83, Sonnet $28, Haiku $4). Everything else is the step 9 test runs, made after the last tool and prompt change. Service AC@1; 95% CI by bootstrap over cases (each case's runs averaged first).

| Model | On-call [95% CI] | OB / SS / TT | Wide delay | Oracle | On-call correct and backed | Calls (median) | $ / on-call run |
|---|---|---|---|---|---|---|---|
| Opus 5.5 | 0.92 [0.87, 0.95] | 0.94 / 0.97 / 0.89 | 0.83 | 0.99 | 0.91 | 9 | 0.145 |
| Haiku 5.5 | 0.90 [0.85, 0.94] | 0.93 / 0.91 / 0.89 | 0.83 | 0.97 | 0.90 | 16 | 0.007 |
| **SFT + GRPO 9B** | **0.89 [0.85, 0.93]** | 0.92 / 0.92 / 0.88 | 0.80 | 0.95 | 0.89 | 9 | 0.001 (0.003) |
| SFT 9B | 0.86 [0.81, 0.90] | 0.92 / 0.87 / 0.83 | 0.69 | 0.95 | 0.85 | 12 | 0.004 (0.007) |
| Sonnet 5.5 | 0.83 [0.77, 0.89] | – | 0.65 | 0.94 | – | – | 0.042 |
| Qwen3.5-9B (base) | 0.77 [0.70, 0.83] | 0.80 / 0.81 / 0.74 | 0.58 | 0.89 | 0.77 | 24 | 0.008 (0.015) |

Local cost is GPU-seconds per run (mean run time ÷ 4 concurrent requests on one H200) at $3.50 an H200-hour, and in brackets at $7; vLLM setup is left out. Claude cost is API-equivalent.

Pre-registered comparisons (paired, b − a [95% CI]; cases better / worse):

| Comparison | AC@1 gap | Cases |
|---|---|---|
| **Primary:** GRPO − base, on-call, 147 cases | +0.13 [+0.08, +0.18]; CIs 0.850–0.932 vs 0.705–0.825 do not overlap: **pass** | 40 / 6 |
| **Primary:** GRPO − base, on-call, TT alone (90) | +0.13 [+0.07, +0.20]; CIs touch at 0.822: **fail** on the strict bar | 26 / 4 |
| SFT − base, on-call | +0.09 [+0.04, +0.14] | 34 / 9 |
| GRPO − SFT, on-call | +0.04 [+0.01, +0.07] | 19 / 7 |
| GRPO − Haiku, on-call | −0.005 [−0.04, +0.03] | 11 / 12 |
| GRPO − Opus, on-call | −0.02 [−0.06, +0.01] | 7 / 17 |
| GRPO − base, wide delay | +0.22 [+0.16, +0.29] | 61 / 8 |
| GRPO − Haiku, wide delay | −0.04 [−0.08, +0.01] | 18 / 28 |
| Wide delay − on-call: GRPO / base | −0.10 [−0.15, −0.04] / −0.19 [−0.28, −0.10] | |
| GRPO − base, oracle | +0.06 [+0.03, +0.10] | 24 / 5 |

- **Training carries to unseen cases, and to an unseen system.** The phase 3 bar holds on all 147 cases. On Train Ticket, which no step trained or tuned on, the gain is the same size (+0.13, paired CI clear of zero), but 90 cases leave CIs wide enough to touch, so TT alone fails the strict bar we wrote down; it is reported as a fail.
- **RL adds a small, real gain over SFT on test** (+0.04, as on dev's +0.05), and makes runs shorter (9 calls vs 12).
- **The trained 9B ties Haiku and Opus on-call** (neither gap's CI excludes zero), at about 1/7 of Haiku's cost and 1/100 of Opus's per run. Its OB / SS / TT scores sit within 0.02 of Haiku's.
- **The biggest gain is on the later page:** wide delay 0.58 → 0.80; the drop from on-call halves (−0.19 → −0.10). It ties Haiku there too, but trails it on TT wide delay (0.69 vs 0.76): finding the fault start from the data on a new system is the weakest spot left.
- **Exploratory (not on the list):** SFT and GRPO tie on oracle (0.95 each), but GRPO leads on wide delay (0.80 vs 0.69), so most of what RL added is finding the start when the page is late.
- **App model (D-019):** by the pre-registered rule (the cheapest model whose AC@1 is not clearly below the best), the SFT + GRPO 9B.
- **Read with care:** every correct GRPO run on-call is backed by evidence check v1 (0.89 correct and backed = 0.89 AC@1), but on TT the check is hand-checked on only 4 of 10 runs (3 agree on first reading; the fourth was root trace rows the labeller missed), so the TT backed share is provisional. One Opus oracle run never submitted and counts as wrong.

## 8. Build plan

About three weeks of focused work, in 16 steps. Each step lists what it teaches and the decision it needs, with Claude's pick. Each phase ends with something that runs and can be shown. Phase 3 is the most likely to run long.

Every step runs the same way:
1. Claude explains the step and its choices, and gives a pick.
2. You decide.
3. Claude builds it.
4. You both read the results.
5. The decision goes in `DECISIONS.md` if it matters.
6. You explain the step back in a few sentences.

### Phase 0: the 1-day check (done)

Leak audit, oracle and on-call views, the MCP server, and Claude and Qwen runs on 20 cases. Results are in section 7.

### Phase 1: make the exam fair and solid (about 5 days)

1. **Tidy the code.** Move `pilot/` into an `onset/` package, with settings in `configs/`, without changing how it behaves. Fix the open issues listed in Status.
   - Learn: how an AI project is laid out, and why settings stay out of logic.
   - Decide: the layout. *Pick: one package with env, tools, agents, eval, train and app parts.*
2. **Build the real detector page** for faults users don't feel (D-005).
   - Learn: how monitoring alerts work: baselines, thresholds and false alarms.
   - Decide: what it watches, how sensitive it is, and whether false alarms before the fault are skipped or shown. *Pick: watch every service's metrics, fire when several move together, and keep skipping false alarms for now.*
   - Also measure how much the alert delay gives away, with no model runs: (a) a fixed-guess baseline, BARO with the pivot at "alert minus the median delay"; (b) where the pilot agents' pivot moves landed, against the true start and against that fixed guess.
3. **Add two arms on the same cases, in one batch of Claude runs.**
   - Exact start, on-call window: if scores drop here too, part of the on-call drop comes from seeing less data, not only from the hidden start.
   - Wide delay: the page fires 1 to 8 minutes after the fault instead of about 2 to 4. If scores hold, agents find the start from the data; if they drop, they were leaning on "the fault is a few minutes before the page". The page is placed at the true start plus a random 1–8 min, and the window starts 10–12 min before it, so at least 2 min of normal data comes before the fault.
   - Both arms draw from their own random stream, so the on-call view does not move. Compare on the cases all arms share (18: `re2-ob-0021`'s start falls outside its on-call window). Haiku and Opus re-run on-call too: 114 runs, about $7.70 API-equivalent at pilot prices.
   - Learn: changing one thing at a time to find what causes an effect (an ablation).
   - Decide: nothing.
4. **Export RE2-SS and RE2-TT** and run the leak audit on each system.
   - Learn: data leakage, meaning how answers sneak into a test.
   - Decide: RE2 only, or RE1 as well (375 more cases, metrics only)? *Pick: RE2 only for now.*
5. **Freeze the train/test split (done, D-012).**
   - Learn: why only unseen cases give an honest score, and how shortcuts like the 5-service pattern push it up.
   - Decided: all of Train Ticket plus one repeat per (fault, service) cell of OB and SS is test; the rest splits into dev and train.
6. **Build evidence check v1 and the results store (done, D-013).** Compare the check with a hand check on 10 runs. Store every result in DuckDB, with one command that rebuilds every table.
   - Learn: graders and verifiers, the part training depends on.
   - Decide: how strict the check is. *Pick: the run looked at the root service's own data, and that data shows a change.*

*Phase 1 is done when* the leak audit is clean on every view, the split is frozen and written down, and one command rebuilds every table.

### Phase 2: measure everyone (about 3 days)

7. **Pick the small model with a bake-off (done, D-008).** Run 4 untrained candidates on the 60 dev cases (never the test split), oracle and on-call, with the same tools and scoring: Qwen3-4B-Instruct-2507 (the pilot model), Qwen3.5-4B, Qwen3.5-9B and Gemma 4 E4B. GPU time only, no Claude usage.
   - Learn: choosing a model on your own task, not on public leaderboards, and why picking on test cases inflates the final score.
   - Decide: which model to train (D-008), weighing score against GPU cost per case and room for GRPO on one H200; and whether a larger MoE model (Qwen3.5-35B-A3B or Gemma 4 26B-A4B) joins step 8 as an untrained baseline. *Pick: the best dense model that leaves room for GRPO; add the MoE as a baseline only.*
8. **Run every agent on the test split (done).** That means BARO, the no-telemetry prior, Haiku, Sonnet, Opus, the picked base model, and the MoE baselines gpt-oss-120b and Qwen3.5-35B-A3B (on-call only): three arms, three runs each, recording cost, time and tokens.
   - Learn: evals, confidence intervals, and trade-offs between cost and speed.
   - Decide: which models, and how many runs. More runs give surer numbers but use more of the Claude subscription. *Pick: all of the above, three runs.*
9. **Read the failed dev runs (done)** and sort them by cause. Then fix the prompt and tools, and re-run on the same dev cases. Never tune on test runs (rule 3).
   - Learn: error analysis, the skill the job uses most.
   - Decide: which fixes to make. *Rule: a fix must help every agent, so the comparison stays fair.*

*Phase 2 is done when* there is a baseline table with confidence intervals, a written list of failure causes, and a score for the trained model to beat.

### Phase 3: train the small model (about 7 days)

10. **Collect teacher runs (done, D-016).** Run Opus and Haiku on training cases, with several alert offsets each, and keep the runs that are correct and supported.
   - Learn: what makes training data good.
   - Decide: how many runs, and what counts as good. *Pick: correct and supported only, a few hundred runs.*
11. **Fine-tune the picked model with LoRA on those runs (SFT)** on the cluster, then evaluate it (done, D-017).
    - Learn: fine-tuning, LoRA, and GPU jobs on Slurm.
    - Decide: when it is good enough to move on. *Pick: when it clearly beats the base model on the dev split (never the test split).*
12. **Run GRPO** with TRL and vLLM (done, D-018). Save checkpoints that let a run resume across 8-hour jobs, and read sample runs at every eval.
    - Learn: reinforcement learning, reward design, and reward hacking.
    - Decide: the reward recipe (credit for service, fault type and evidence; the tool-call budget) and the group size. *Pick: start from the draft in section 4.6, with groups of 8.*
13. **Final exam (done, D-019):** base vs SFT vs SFT + GRPO vs Claude, on the test split.
    - Learn: how to report a result honestly, including a small one.
    - Decide: which model the app uses. *Pick: the best score per dollar.*

*Phase 3 is done when* the trained model beats the base model on the test split with confidence intervals that do not overlap, and its cost per case is reported next to Haiku and Opus. A small or zero gain from RL is reported as it is.

### Phase 4: the app and shipping (about 5 days)

14. **Build the on-call app** with LangGraph: a page goes in, the agent investigates, and an incident note comes out.
    - Learn: agent frameworks, and how to turn a model into a product.
    - Decide: what the note shows, and which model runs it. *Pick: root cause, evidence, confidence and next step; the trained Qwen by default, with Claude as a setting.*
15. **Add tracing and the CI eval gate,** and make the MCP server installable in Claude Code and Claude Desktop.
    - Learn: observability, and how to test AI systems automatically.
    - Decide: what blocks a pull request. *Pick: any leak, any changed grade on replay, or a changed exam (D-021).*
16. **Write it up.** README results with charts, a short write-up, an upstream pull request adding on-call mode to RCAEval, and the LinkedIn post.
    - Learn: how to present results so others trust them.
    - Decide: the headline claim. *Pick: the strongest claim the numbers support, with n and cost beside it.*

*Phase 4 is done when* someone new can run a case from the README alone, and CI fails a pull request that leaks the fault start or lowers the replay score.

## 9. Repo map

```
CLAUDE.md            rules for Claude Code sessions in this repo
PROJECT.md           this guide
DECISIONS.md         the design choices that matter, and why
HPC.md               how to use the Explorer cluster: rules, setup, procedures
README.md            the short public version
pyproject.toml       dependencies (uv); RCAEval comes from GitHub at commit 3c3e25f (v1.12.3)
configs/default.toml every setting: cases, seed, split, alert rule, window, models, paths
configs/split.toml   the frozen train/dev/test case ids (D-012); case ids only
onset/
  cli.py             the one command: uv run onset <audit|views|split|run|run-local|...|app|app-calibrate>
  app.py             the on-call app: LangGraph graph, consensus, note (D-020)
  trace.py           app tracing: OpenTelemetry spans to a file, then to Langfuse (D-023)
  config.py          loads the settings file
  env/               the exam: alerts.py (alert rule, detector), views.py (oracle + on-call views),
                     audit.py (leak audit of the export, built views and the split)
  tools/             what the agent calls: toolkit.py (window, pivot), mcp_server.py (logs every call), mcp_app.py (the installable server)
  agents/            prompts.py, claude.py (claude -p), local.py (vLLM models + local-check), baro.py
  eval/              the only code that reads answers: answers.py, cases.py (picks cases), split.py (builds the split),
                     evidence.py (evidence check), calibrate.py (app confidence on dev), gate.py (CI gate), prior.py (no-telemetry prior), score.py (grades, rebuilds the DuckDB store)
tests/               edge cases and leak checks; replay/ holds the gate's saved dev runs, answers, grades and exam
.github/workflows/   gate.yml: tests and `onset gate` on every push to main and pull request
cluster/
  run_local.sbatch   serves a [[local.models]] model with vLLM and runs `onset run-local` next to it
  serve_qwen.sbatch  serves one model for a quick check (settings from the environment)
  sync.sh            pushes code to Explorer and pulls runs back, through the xfer node
```

Not in git (rebuilt from the steps in section 10):

```
data/                raw RCAEval data (RE2-OB is 8.1 GB)
agent_tasks/         blind export and the answers file
views/               oracle and on-call views (hard links into agent_tasks/)
runs/onset.duckdb    results store, rebuilt from the run folders by `onset score`
runs/<mode>-<model>/  config.toml (the settings used), then one folder per case:
                     prediction.json, calls.jsonl, results.jsonl, submission.json,
                     stdout.json, stderr.txt (Claude), trajectory.jsonl (Qwen)
```


## 10. Running it

Setup, from the repo root:

```bash
uv sync
uv run rcaeval-agent export --dataset re2-ob --out agent_tasks   # downloads RE2-OB (8.1 GB, about 10 min)
```

Build, check, run, score:

```bash
uv run onset views                  # builds both views
uv run onset audit                  # leak audit over all 90 cases, then the built views
uv run onset run                    # Claude models in configs/default.toml, plus BARO
uv run onset score                  # prints tables, rebuilds runs/onset.duckdb
uv run pytest
```

The test split (step 8):

```bash
uv run onset views --split test --modes oracle oncall widedelay
uv run onset audit --split test --modes oracle oncall widedelay
uv run onset prior --split test                                   # no-telemetry prior, free
uv run onset run --split test --batch 1/4 --limit 1 --modes oncall   # smoke test: 1 case per system
uv run onset run --split test --modes oncall --runs 3              # finished runs are skipped
```

Local models on the cluster (details in the local, git-ignored `HPC.md`):

```bash
cluster/sync.sh push                                             # code to /scratch via the xfer node
ssh explorer 'sbatch -p gpu-short /scratch/$USER/onset/cluster/run_local.sbatch qwen35-9b --modes oncall --runs 3'
cluster/sync.sh pull dev && uv run onset score                   # runs back, then grade
```

The job installs vLLM on the node, serves the model on its own port, runs `local-check`, then `run-local`, and copies runs back even when it is cancelled.

Runs resume: a case that already has a `prediction.json` is skipped.

## 11. Compute

- **Mac:** data prep, Claude runs, scoring. Claude runs use the subscription, and full eval runs use up its limits, so run them on purpose.
- **Explorer (Northeastern HPC):** vLLM serving and training.
  - Partitions: `gpu` (up to 8 hours, up to 4 GPUs per user), `gpu-short` (2 hours, up to 2 GPUs), `gpu-interactive`. The H200 (141 GB) is the best GPU on Explorer; A100s and older cards also exist.
  - The driver is 570.86.15 (CUDA 12.8). The vLLM 0.32.0+cu129 wheel runs every local model (set in `[local]`).
  - Install vLLM on the node's local `/tmp` inside the job. The shared scratch disk is too slow.
  - The cluster's `http_proxy` catches `localhost`. Use `curl --noproxy "*"` for local checks.
  - Cancel jobs by job id: `scancel <jobid>`.
- **Training budget:** a 9B model with LoRA fits one H200; GRPO rollouts are about 6× slower than a 4B model's. Runs longer than 8 hours need checkpoints that resume.

## 12. Risks

| Risk | What we do about it |
|---|---|
| The model learns the "only 5 services" pattern instead of the skill | Report the no-telemetry prior; test on a held-out system where the pattern does not carry over |
| Small samples make claims noisy | Use all 270 RE2 cases, three runs, and confidence intervals |
| RL adds little at 9B; published gains are about 1–8 points | SFT warm start first; report the gain as it is; the environment and evals carry the project either way |
| Reward hacking: plausible guesses without evidence | The evidence check is part of the reward; read sample runs at every eval |
| Generated alerts look unrealistic | The rule follows Prometheus defaults; report results by alert type |
| Cluster limits: 8-hour cap, queues, the CUDA 12.8 pin | Checkpoint and resume; keep jobs short; stay on the pinned vLLM wheel |
| Claude subscription limits | Measure usage before big runs; run full evals sparingly |
| Disk space | RE2-OB alone is 8.1 GB; check free space before exporting SS and TT |

## 13. Open questions

1. **Reward weights** and the tool-call budget.
2. **RE1 and RE3.** RE1 (375 metrics-only cases) could add training volume. RE3 (code-level faults) could be a harder stretch test.
3. **False alarms before the fault.** Skipped and counted for now. Real on-call gets them; show them as extra pages later?
4. **Waiting for data.** Should the agent be able to wait for more telemetry after the page? That would make the task longer-horizon.

## 14. Related work

We do not claim to be first. These are the closest pieces of work and how Onset differs:

| Work | What it did | How Onset differs |
|---|---|---|
| Hussain & Farrukh (Research Square, Oct 2026) | Shifting the onset by ±120 s broke statistical methods and a single-call LLM pipeline (0.87 → 0.27) | Tool-using agents; alert time from a monitoring rule instead of a fixed shift; a trained model |
| OpenRCA 2.0 | Re-runs the queries an agent cites as evidence | Evidence check over RCAEval's tools; used in the reward |
| Cloud-OpsBench | Measures answers that are correct but not supported | Same idea, applied in on-call mode and to training |
| ThinkFL | GRPO-trained 3B model for root-cause analysis | Trained and tested without the leaked onset |
| arXiv 2611.02416 | Qwen3-4B trained with DPO for root-cause analysis | GRPO with an evidence-gated reward; on-call mode |
| OmniSRE | 27B model trained with RL on RCAEval (README only) | Small model, public method, honest test |
| Buljić (arXiv 2609.27069) | With only 5 faulted services, a model with no telemetry reaches Avg@5 0.488 | We report that prior and test on a held-out system |
| Resolve AI SRE-1 (Nov 2026) | 27B model for SRE work, trained with RL only | Open, reproducible, small |

## 15. Words used here

- **On-call:** the engineer whose turn it is to respond when something breaks.
- **Page / alert:** the message a monitoring rule sends when a signal crosses a threshold.
- **Root cause:** the service where the fault started, and what kind of fault it is.
- **Fault injection:** breaking a service on purpose (CPU hog, memory leak, network delay, packet loss, disk load, socket faults) to create a case with a known answer.
- **Onset:** the moment the fault starts. Hidden from the agent in on-call mode.
- **Pivot:** the point in time the tools use to split "before" from "after".
- **p90 latency:** the response time that 90% of requests beat.
- **Telemetry:** metrics, logs and traces together.
- **BARO:** a statistical method that ranks series by how much they changed after a point in time.
- **ReAct:** the basic agent loop: think, call a tool, read the result, repeat.
- **MCP (Model Context Protocol):** a standard way to give any AI app a set of tools.
- **SFT (supervised fine-tuning):** training a model to copy example answers.
- **GRPO:** a reinforcement-learning method that compares a group of attempts at the same task and pushes the model toward the better ones.
- **LoRA:** training a small add-on to the model instead of all its weights. Cheaper and faster.
- **vLLM:** a fast server for running open models.
- **LangGraph:** a framework for building agents as graphs of steps.
- **AC@k:** the share of cases where the root cause is in the top k answers.
- **Reward hacking:** when a model finds a way to score well without doing the real task.
