# Onset

**An AI on-call agent that finds which service caused an outage, using only the alert and the system's own data.**

I trained a 9B open model to do this without being told when the fault began. It named the right service in 89% of runs, within a few points of Claude Opus, at about 1/100 of the cost per run.

| Model | Right service | Cost per run |
|---|---|---|
| Claude Opus 5.5 | 92% | $0.145 |
| Claude Haiku 5.5 | 90% | $0.007 |
| **Onset 9B (trained)** | **89%** | **$0.0015** |
| Same 9B before training | 77% | $0.008 |

*147 test incidents, 3 runs each, none used in training. The 9B's cost is estimated from GPU time at $3.50 an hour, without startup or idle time.*

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/cost-dark.svg">
  <img src="docs/cost-light.svg" alt="Accuracy against cost per run for seven models. The trained 9B is the cheapest and scores 89%, next to Claude Haiku at 90% and Claude Opus at 92%.">
</picture>

## The problem

When one service breaks, the services that depend on it start failing too. The on-call engineer gets an alert that says "the website is slow" and has to find the one service that started it.

AI agents for this job are usually tested on benchmarks that tell them the exact second the fault began. A real alert never says that. Deleting the field doesn't fix it either: in RCAEval, the benchmark I used, the fault starts at the exact middle of the metrics file in 268 of 270 incidents.

Onset rebuilds those incidents the way an engineer would meet them. An alert rule fires some time after the fault, and the agent sees only the minutes around that alert. It has to work out when things went wrong, then where.

## What training changed

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/training-dark.svg">
  <img src="docs/training-light.svg" alt="Right service named before training, after learning from examples, and after reinforcement learning. Normal alert: 77, 85, 89 percent. Late alert: 58, 69, 80 percent.">
</picture>

The model first learned from good investigations by Claude (supervised fine-tuning). It then practiced on training incidents and was rewarded for right answers it had evidence for (reinforcement learning with GRPO).

Training also made it quicker. It now needs about 9 tool calls per incident, down from 24.

## How it works

```mermaid
flowchart LR
    A[Alert] --> B["3 investigations<br/>in parallel"]
    B --> C{"Do they agree, and<br/>does the data back it?"}
    C -- no --> D["2 more<br/>investigations"]
    D --> E
    C -- yes --> E[Incident note]
    E --> F[A person approves]
```

Each investigation is the model calling tools that read metrics, logs and traces. The evidence in the note is computed from the tool results, never copied from what the model wrote. This is a real note from the trained 9B, shortened:

```text
Page:        [FIRING] frontend p90 latency 3.8x baseline for 1m
Root cause:  currencyservice (socket)
Confidence:  high; 3 of 3 runs agree; own data shows the change
Evidence:    currencyservice_socket   4.0 -> 17.04
             currencyservice_latency  0.053 -> 0.146
             currencyservice_cpu      33.164 -> 46.698
Next step:   Check currencyservice's open connections and network errors.
```

Every step is recorded, so I can see how the model reached an answer. This is the same run in Langfuse: 15 model calls and 32 tool calls in about 10 seconds.

<img src="docs/langfuse.png" width="430" alt="Langfuse graph of one run: intake, three parallel investigations, 15 model calls, the tools they called, then verify, note and review.">

## Try it in Claude

You need [uv](https://docs.astral.sh/uv/) and git. The first command installs Onset, and the second adds it to Claude Code:

```bash
uvx --python 3.12 --from git+https://github.com/abhishektuteja01/onset onset --help
claude mcp add --scope user onset -- uvx --python 3.12 --from git+https://github.com/abhishektuteja01/onset onset mcp
```

Then ask: "Investigate fake-1 with onset." The Claude model in your chat does the thinking, using Onset's tools. Four small demo incidents are built in, and 57 real ones download when you first open them (1 to 6 MB each).

<img src="docs/claude-desktop.png" alt="Claude Desktop answering 'Investigate fake-1 with onset': it names cartservice with a CPU fault and lists the traces and logs that back it.">

<details>
<summary>Claude Desktop setup</summary>

For Claude Desktop, run the first command, quit the app, add this to `claude_desktop_config.json` (keep what is already there), then open it again. On a Mac the file is in `~/Library/Application Support/Claude/`, on Windows in `%APPDATA%\Claude\`. Use the full path that `which uvx` prints:

```json
{"mcpServers": {"onset": {
  "command": "/full/path/to/uvx",
  "args": ["--python", "3.12", "--from", "git+https://github.com/abhishektuteja01/onset", "onset", "mcp"]
}}}
```

</details>

## What I built

| Part | What it does | Where |
|---|---|---|
| Fair test | Turns a public benchmark into realistic alerts, and checks that nothing gives the fault time away | [`onset/env`](onset/env) |
| Evaluation | Grades every run, checks its evidence, and reports 95% ranges. The final comparisons were written down before the test runs | [`onset/eval`](onset/eval), [`compare_test.toml`](configs/compare_test.toml) |
| Model training | Fine-tuning and GRPO with LoRA on one H200 GPU | [`onset/train`](onset/train) |
| On-call app | LangGraph app with parallel runs, human approval and resume | [`onset/app.py`](onset/app.py) |
| MCP server | Lets any Claude chat investigate the incidents | [`onset/tools`](onset/tools) |
| Tracing | OpenTelemetry records of every step, viewed in Langfuse | [`onset/trace.py`](onset/trace.py) |
| CI gate | Fails on a leaked fault time, a changed grade, or a prompt change without new test runs | [`gate.yml`](.github/workflows/gate.yml) |

## Limits

- **Unseen systems need more proof.** On Train Ticket, which the model never trained on, it gained the same 13 points (74% to 88%). The 95% ranges before and after still touch, so it missed the bar I set before the test.
- **It is better at where than what.** It names the right service in 89% of runs, but the right fault type (CPU, memory, network and so on) in 59%. Opus gets 60%.
- **It has only seen saved incidents.** They come from three demo systems with faults injected on purpose. Onset does not connect to live monitoring yet.
- **Opus may still be better.** The gap was 2 points, and the data fits anything from 6 points behind to 1 ahead.

## Run the evaluation yourself

This downloads about 8 GB of incidents and uses your Claude subscription.

```bash
git clone https://github.com/abhishektuteja01/onset && cd onset
uv sync
uv run rcaeval-agent export --dataset re2-ob --out agent_tasks
uv run onset views                  # build the on-call incidents
uv run onset audit                  # check that nothing leaks
uv run onset run --models haiku
uv run onset score
```

[PROJECT.md](PROJECT.md) has the full results and how each part works. [DECISIONS.md](DECISIONS.md) records the main choices and why I made them.

## License and credits

Onset's code is under the [MIT license](LICENSE). It is built on [RCAEval](https://github.com/phamquiluan/RCAEval) (code MIT). The incidents come from its dataset by Luan Pham ([Zenodo](https://doi.org/10.5281/zenodo.14590730), CC BY 4.0). Onset cuts them to a window around an alert and removes the fault start.
