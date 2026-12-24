# Onset: project guide

How Onset works, what it scored, and how to run it. The [README](README.md) is the short version. The reasons behind each choice are in [DECISIONS.md](DECISIONS.md).

## Status and next step

- **Done:** steps 1 to 15, plus on-call test runs of Opus 5.6 and Sonnet 5.6. The trained model, the on-call app, tracing, the CI gate and the installable MCP server all work.
- **Next:** finish step 16: the LinkedIn post, then follow up on the [RCAEval pull request](https://github.com/phamquiluan/RCAEval/pull/105). The repo is public, the `cases-v1` release is up, and the trained model is on Hugging Face.
- **Open issues:**
  - `onset views --modes widedelay` alone overwrites `oncall-<ds>.alerts.csv` with only the wide-delay column. Build it together with on-call.
  - The weak spots under [Known limits](#known-limits). Fixing any of the first four changes the tools, views or scoring, so every baseline would re-run.

**Contents:** [The idea](#the-idea) · [How it works](#how-it-works) · [Results](#results) · [Known limits](#known-limits) · [Running it](#running-it) · [Repo map](#repo-map) · [Build steps](#build-steps) · [Related work](#related-work) · [Words used here](#words-used-here)

## The idea

When one service in a large system breaks, the services that depend on it look sick too. The on-call engineer gets an alert such as "[FIRING] frontend p90 latency 3.3x baseline for 1m" and has to find the service that started it.

RCAEval, a public benchmark for this job, tells the agent the exact second the fault began. Real on-call never does. Deleting that field is not enough, because the fault also sits at the exact middle of the metrics file in 268 of 270 cases.

Onset does four things:

1. **Fair test.** The agent gets a realistic alert and the data around it, with no hint of when the fault began.
2. **Strict grade.** Naming the right service is *correct*. It is also *backed* only if the agent looked at that service's own data first and the data shows a change.
3. **Small trained model.** Qwen3.5-9B learns from good investigations, then from rewards.
4. **Working app.** The trained model runs in an on-call app with tracing and a person's approval.

## How it works

```
RCAEval incident (the answer is kept in a separate file)
   -> on-call view: an alert, and the data around it
   -> tools: metrics, logs, traces, call graph, submit
   -> agent: Claude, or a local model
   -> scorer (reads the answer; the agent never can) + evidence check
```

### Incidents

The 270 RE2 cases of RCAEval: 90 each from Online Boutique (OB), Sock Shop (SS) and Train Ticket (TT). Each has one fault injected on purpose: CPU, memory, disk, delay, packet loss or socket. Sock Shop has no traces.

| Split | Cases | Used for |
|---|---|---|
| Train | 60 (OB, SS) | training data only |
| Dev | 60 (OB, SS) | picking models, fixing tools and prompt |
| Test | 150 (30 OB, 30 SS, all 90 TT) | the final numbers |

Train Ticket is never trained or tuned on, so it shows whether the skill carries to a new system. A case where no alert fires is left out of on-call scoring, which leaves 57 train, 57 dev and 147 test cases.

### Alerts and views

An alert rule in the style of Prometheus watches the website's p90 latency and error rate. Many faults barely move those, so a system-wide detector pages instead when at least two services act strangely. It names no service.

| View | What the agent knows |
|---|---|
| **On-call** (the main test) | the alert, and data from 8–10 min before it to 0.5–2 min after |
| **Wide delay** | the same, but the alert comes 1–8 min after the fault |
| **Oracle** | the exact fault start, as in RCAEval |
| **Exact** | the exact fault start with only the on-call data (used once, in step 3) |

Tools compare "before" and "after" a point in time called the pivot. It starts at the alert, and the agent can move it to find when things really changed. The leak audit (`onset audit`) checks every view for anything that gives the start away.

### Tools

| Tool | What it returns |
|---|---|
| `describe_case` | the system, the alert, the data available and the candidate services |
| `list_metrics`, `get_metric` | metric names, and one metric over time |
| `rank_anomalies` | what moved most after the pivot, in metrics, logs or traces |
| `search_logs` | matching log lines, grouped, with counts before and after |
| `trace_summary` | requests, errors and latency per service, before and after |
| `call_graph` | which service calls which |
| `submit` | the final ranked answer |

There are two MCP servers. `onset/tools/mcp_server.py` holds one case and is used for scored Claude runs. `onset mcp` is the one people install: the chat picks from four made-up incidents and the 57 dev cases. Its runs are never scored.

### Agents

- **Claude** runs through `claude -p` in an empty folder, with every built-in tool and user setting off, so it sees only the case.
- **Local models** run on vLLM through a plain tool loop (`onset/agents/loop.py`).
- **BARO** is a statistical ranker with no language model.
- **The prior** guesses from how often each service was at fault in the train split. It reads no data.

### Evidence check

An answer is backed when, before submitting, the run did one of these for the service it named:

- pulled one of its metrics, and the series moves at least 5 standard deviations;
- pulled its traces, and p90 latency or error rate moves 1.5x.

Seeing the service in a ranked list does not count. The check agreed with a blind hand check on 9 of 10 pilot runs and 9 of 10 Train Ticket runs.

### Training

1. **Learning from examples (SFT).** Haiku and Opus investigated the train cases. Runs that were correct and backed became 411 training transcripts for a LoRA adapter. 34 minutes on one H200.
2. **Learning from rewards (GRPO).** The model practises on the 32 train cases where its attempts scored differently, 8 tries at a time, and is pushed toward the better ones. The right service earns 1.0, the top three 0.3, the right fault type 0.2 more. An answer with no evidence earns nothing. 200 steps, 13.4 H200-hours.

### The app

`onset app` is a LangGraph graph: three investigations in parallel, then an evidence check, then an incident note. If the runs disagree or the evidence is missing, two more go out. A person approves the note before it is saved as final, and a stopped run can resume. Confidence is how often the model was right on dev cases with the same agreement and evidence result.

Every run is traced with OpenTelemetry to `runs/app/<thread>/trace.jsonl`. To send traces to Langfuse, put this in `.env.tracing` (git-ignored):

```
OTEL_EXPORTER_OTLP_ENDPOINT=https://us.cloud.langfuse.com/api/public/otel
OTEL_EXPORTER_OTLP_HEADERS="Authorization=Bearer sk-lf-...,langfuse-project-id=...,x-langfuse-ingestion-version=4"
```

### The CI gate

Every push to `main` and every pull request runs the tests and `onset gate`. It needs no model and no secrets.

- **Leaks:** builds views of four made-up incidents and audits them.
- **Replay:** re-grades 171 saved runs. Any changed grade fails.
- **Exam:** fails if the prompts, tools, tool results, model sampling or evidence thresholds changed.

A second job, `install-smoke`, installs the package the way a stranger would and solves a made-up incident. The gate cannot tell whether a new prompt is better. That needs a full model run.

## Results

### Final test

147 on-call test cases, 3 runs each. "Right service" means ranked first. Brackets are 95% ranges, from resampling cases. The comparisons and the pass bar were committed before the trained models were tested (`configs/compare_test.toml`). The 5.6 models were added later, with their own comparisons committed before their runs (`configs/compare_5_6.toml`).

| Model | Right service | OB / SS / TT | Wide delay | Oracle | Correct and backed | Cost per run |
|---|---|---|---|---|---|---|
| Opus 5.6 | 0.98 [0.95, 1.00] | 1.00 / 0.98 / 0.97 | – | – | 0.97 | $0.227 |
| Sonnet 5.6 | 0.95 [0.91, 0.98] | 0.98 / 0.93 / 0.94 | – | – | 0.95 | $0.126 |
| Opus 5.5 | 0.92 [0.87, 0.95] | 0.94 / 0.97 / 0.89 | 0.83 | 0.99 | 0.91 | $0.145 |
| Haiku 5.5 | 0.89 [0.85, 0.94] | 0.93 / 0.89 / 0.89 | 0.83 | 0.97 | 0.89 | $0.007 |
| **Onset 9B (SFT + GRPO)** | **0.89 [0.85, 0.93]** | 0.92 / 0.92 / 0.88 | 0.80 | 0.95 | 0.89 | $0.0015 |
| 9B after SFT only | 0.85 [0.81, 0.90] | 0.92 / 0.87 / 0.83 | 0.69 | 0.95 | 0.85 | $0.004 |
| Sonnet 5.5 | 0.83 [0.77, 0.89] | 0.89 / 0.86 / 0.80 | 0.65 | 0.94 | 0.72 | $0.049 |
| 9B before training | 0.77 [0.70, 0.83] | 0.80 / 0.81 / 0.74 | 0.57 | 0.89 | 0.77 | $0.008 |
| gpt-oss-120b | 0.76 [0.70, 0.83] | – | – | – | 0.71 | $0.005 |
| Qwen3.5-35B-A3B | 0.76 [0.69, 0.82] | – | – | – | 0.76 | $0.007 |
| BARO (1 run) | 0.30 [0.22, 0.37] | 0.29 / 0.17 / 0.34 | 0.23 | 0.43 | – | – |
| Prior (1 run) | 0.08 [0.04, 0.13] | 0.21 / 0.14 / 0.02 | – | – | – | – |

Claude's cost is the API price of the same tokens; the runs used a subscription. Local cost is GPU time at $3.50 an H200-hour with 4 runs at once, without start-up time. At $7 an hour it doubles.

Paired gaps on the same cases:

| Comparison | Gap [95% range] | |
|---|---|---|
| Trained 9B vs before training, all 147 cases | +0.13 [+0.08, +0.18] | **passes** the bar: the two models' ranges do not overlap |
| Trained 9B vs before training, Train Ticket only (90) | +0.13 [+0.07, +0.20] | **misses** the bar: the ranges touch at 0.822 |
| GRPO vs SFT only | +0.04 [+0.01, +0.07] | |
| Trained 9B vs Haiku 5.5 | 0.00 [−0.03, +0.03] | no clear gap |
| Trained 9B vs Opus 5.5 | −0.02 [−0.06, +0.01] | no clear gap |
| Trained 9B vs Opus 5.6 | −0.08 [−0.12, −0.05] | clearly behind |
| Trained 9B vs Sonnet 5.6 | −0.05 [−0.09, −0.02] | clearly behind |
| Opus 5.6 vs Opus 5.5 | +0.06 [+0.03, +0.10] | better on 15 cases, worse on 0 |
| Sonnet 5.6 vs Sonnet 5.5 | +0.12 [+0.07, +0.17] | better on 22 cases, worse on 0 |
| Trained 9B vs before training, wide delay | +0.23 [+0.16, +0.29] | |

- **The skill carries over.** The gain on Train Ticket, which it never trained on, is the same size as the gain overall.
- **Late alerts improved most:** 0.57 before training, 0.80 after.
- **The fault type is harder than the service.** The trained 9B gets both right in 59% of runs, Opus 5.5 in 60%, Opus 5.6 in 71%. Delay and packet loss both count as "latency", so this means the right kind of metric, not the exact fault.
- **The 5.6 models investigate more:** a median of 16 tool calls, against 9 for Opus 5.5 and 5 for Sonnet 5.5.

### What moved the scores

| Change | Measured on | Result |
|---|---|---|
| Hiding the fault start (first tools) | 147 test cases, 1 run | Opus −0.14, Haiku −0.22, Sonnet −0.29, BARO −0.14 |
| Better anomaly ranking and trace summary | 57 dev cases, 3 runs | Opus 0.88 → 0.96, Haiku 0.65 → 0.91, Sonnet 0.47 → 0.84, base 9B 0.48 → 0.80 |
| "Check your top suspect's own data" in the prompt | 57 dev cases, 3 runs | Sonnet's backed share of correct answers 31% → 80%; no clear change in accuracy for any model |
| SFT | 57 dev cases, 3 runs | 0.78 → 0.88, and 25 → 9 tool calls (median) |
| GRPO | 57 dev cases, 3 runs | 0.88 → 0.94, every correct answer backed |

- **The ranking tool mattered most.** Noisy, nearly flat metrics had been burying slow faults. Every agent gained, so today's scores are not comparable with runs made before that change.
- **Hiding the start is what makes on-call hard.** In a pilot on 18 cases (1 run each), giving the exact start with only the on-call data scored the same as the full data for Opus and Haiku.
- **Bigger open models were no better** than the untrained 9B.
- **Thinking mode did not help the 9B:** 0.78 with and without it, at 1.9x the time (57 dev cases, 3 runs).

Claude API-equivalent cost: about $143 for the first test runs, $53 for the dev re-runs, $147 for the test re-runs, $30 for the teacher runs, $116 for the final test and $156 for the 5.6 test runs. Every Claude score in the table above is from a 5.5 model.

## Known limits

- **The test is nearly full for the best models.** Opus 5.6 missed only one case in all three runs, so better models will be hard to tell apart. RCAEval is also public, so newer models may have seen some of it in training.
- **Late alerts can hide the start.** The ranking takes "normal" from data up to 3 min before the pivot, so a late alert lets fault data into "normal". In 4 of 147 test cases the view starts after the fault.
- **Short periodic CPU bursts fool agents,** mostly on Train Ticket.
- **The evidence check misses some delays.** A delay at a service can show only on its callers' traces, which the check does not count. Some trace rows also rest on few requests.
- **False alarms before the fault are skipped.** Real on-call shows them. On Train Ticket the detector fired early in 76 of 90 cases.
- **BARO's score swings** with small changes to the window, so one BARO number on a few cases says little.
- **The incidents are recorded,** from three demo systems. Nothing here has run on a live one.

All five test cases that Opus 5.5 and Haiku 5.5 missed in every run were checked by hand, and their labels are right.

## Running it

To try it in Claude, the [README](README.md#try-it-in-claude) has one command. The steps below rebuild the full experiment. They need [uv](https://docs.astral.sh/uv/), the RCAEval data (about 4 GB to download, 35 GB on disk), a logged-in [Claude Code](https://claude.com/claude-code) and, for the local models, a GPU. The three-run Claude test below used about $88 of tokens at API prices with the 5.5 models. The names `opus`, `sonnet` and `haiku` always mean the newest release, and the saved runs under them are 5.5. To add another version, pass its full name, such as `--models claude-opus-5-6`, so the two don't mix.

To run only the trained model, follow the [README](README.md#run-the-trained-model). Its weights are on [Hugging Face](https://huggingface.co/abhishektuteja/onset-9b).

Get the data, once per system (`re2-ob`, `re2-ss`, `re2-tt`):

```bash
uv sync
uv run rcaeval-agent export --dataset re2-ob --out agent_tasks
```

Build the test views, check them, run and score:

```bash
uv run onset views --split test --modes oracle oncall widedelay
uv run onset audit --split test --modes oracle oncall widedelay
uv run onset run --split test --modes oncall --runs 3 --limit 1   # smoke test: 1 case per system
uv run onset run --split test --modes oncall --runs 3
uv run onset score
```

Local models run on a Slurm GPU node. The job installs vLLM, serves the model and runs the cases. `cluster/sync.sh` reads the login details from `cluster/local.env` and copies code and training files, so copy `views/` over yourself. Never copy `agent_tasks/`, which holds the answers.

```bash
cluster/sync.sh push
sbatch cluster/run_local.sbatch qwen35-9b --split test --modes oncall --runs 3   # on the cluster
cluster/sync.sh pull test
uv run onset score
uv run onset compare --plan configs/compare_test.toml   # skips models that have no runs
```

Finished runs are skipped, so any command can be run again after a stop. `uv run onset --help` lists every command. Training runs from `cluster/train_sft.sbatch` and `cluster/grpo.sbatch`; each file starts with its instructions. Settings are in `configs/default.toml`.

## Repo map

```
configs/       settings, the frozen split, the test plan, case fingerprints
onset/env/     alerts, views, leak audit, made-up incidents, case downloads
onset/tools/   the agent's tools and both MCP servers
onset/agents/  Claude, local models, BARO, prompts
onset/eval/    the code that reads answers: scoring, evidence check, comparisons, CI gate, charts
onset/train/   SFT and GRPO
onset/app.py   the on-call app; onset/trace.py traces it
cluster/       Slurm jobs and file sync
tests/         edge cases and leak checks; replay/ holds the gate's saved runs
docs/          README images and results.json
```

Not in git: `data/`, `agent_tasks/` (cases and answers), `views/` and `runs/`.

## Build steps

Code comments and settings refer to these step numbers.

| Step | What | Decision |
|---|---|---|
| 1 | Package layout and settings | |
| 2 | Detector page, alert-delay check | D-005 |
| 3 | Two extra views: exact start, wide delay | D-011 |
| 4 | Sock Shop and Train Ticket, leak audit | |
| 5 | Train, dev and test split | D-012 |
| 6 | Evidence check, results store | D-013 |
| 7 | Small-model bake-off | D-008 |
| 8 | Every agent on the test split | D-007 |
| 9 | Error analysis, tool and prompt fixes | D-014, D-015 |
| 10 | Teacher runs | D-016 |
| 11 | SFT | D-017 |
| 12 | GRPO | D-018 |
| 13 | Final test | D-019 |
| 14 | On-call app | D-010, D-020 |
| 15 | CI gate, MCP server, tracing | D-021 to D-024 |
| 16 | Write-up, going public | |

## Related work

Onset is not the first in this area. The closest work:

| Work | What it did | What Onset does differently |
|---|---|---|
| Hussain & Farrukh (Research Square, Oct 2026) | Shifting the fault start by 120 s broke statistical methods and a one-call LLM pipeline | Agents with tools, a realistic alert, a trained model |
| Buljić (arXiv 2609.27069) | A model with no data scores well when only 5 services ever fail | Reports that prior and tests on a held-out system |
| OpenRCA 2.0, Cloud-OpsBench | Check whether answers are supported by evidence | Uses the check in the training reward too |
| ThinkFL, arXiv 2611.02416 | Train small models for root-cause analysis | Hides the fault start in training and testing |
| [Resolve AI SRE-1](https://resolve.ai/labs) | Trains a 27B model with RL for this work, sold as a product | A smaller model, with public code and weights |

## Words used here

- **Root cause:** the service where the fault started, and the kind of fault.
- **Onset:** the moment the fault starts.
- **Pivot:** the time that splits "before" from "after" in the tools.
- **p90 latency:** the response time that 90% of requests beat.
- **AC@1, AC@3:** how often the right service is ranked first, or in the top three.
- **MCP:** a standard way to give an AI app a set of tools.
- **LoRA:** training a small add-on instead of the whole model.
- **SFT:** training a model to copy good examples.
- **GRPO:** training that compares several attempts at one task and favours the better ones.
- **vLLM:** a server for running open models.
