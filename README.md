# Onset

**An AI on-call agent that finds which service caused an outage.**

I trained a 9B open model to do this from the alert and the system's own data. It named the right service in 89% of runs, up from 77% before training. Claude Opus 5.6 got 98%. My model runs at about 1/150 of the cost.

<br>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/cost-dark.svg">
  <img src="docs/cost-light.svg" alt="Right service: Claude Opus 5.6 98%, Claude Sonnet 5.6 95%, Claude Opus 5.5 92%, Claude Haiku 5.5 89%, Claude Sonnet 5.5 83%, Onset 9B (trained) 89%, Same 9B before training 77%. The trained 9B is also the cheapest.">
</picture>

<sub>147 test incidents, 3 runs each, none used in training. The 9B's cost is estimated from GPU time at $3.50 an hour.</sub>

<br>

## Why it's hard

By the time the alert says "the website is slow," several services look broken.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/incident-dark.svg">
  <img src="docs/incident-light.svg" alt="Illustration: the cart service slows down first, then checkout, then the website. The alert fires last.">
</picture>

The public benchmark I used gives away the exact second the fault began. A real alert never does, so Onset removes that hint.

<br>

## How it works

```mermaid
flowchart LR
    A[Alert] --> B[3 investigations] --> C[Check the evidence] --> D[Incident note] --> E[A person approves]
```

The model reads metrics, logs and traces through tools. It learned first from good investigations by Claude, then by practicing with rewards (GRPO).

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/training-dark.svg">
  <img src="docs/training-light.svg" alt="The 9B before training, after examples, after rewards, then Claude Opus 5.5. Normal alert: 77%, 85%, 89%, 92%. Late alert: 57%, 69%, 80%, 83%.">
</picture>

<details>
<summary>See every step of one run</summary>
<br>
<img src="docs/langfuse.png" width="430" alt="Langfuse graph of one run: intake, three parallel investigations, 15 model calls, the tools they called, then verify, note and review.">
</details>

<br>

## Try it in Claude

Here Claude does the investigating, with Onset's tools. To run my trained model instead, see [below](#run-the-trained-model).

You need [uv](https://docs.astral.sh/uv/) and git.

```bash
claude mcp add --scope user onset -- uvx --python 3.12 --from git+https://github.com/abhishektuteja01/onset onset mcp
```

Then ask: **"Investigate fake-1 with onset."**

<img src="docs/claude-desktop.png" alt="Claude Desktop answering 'Investigate fake-1 with onset': it names cartservice with a CPU fault and lists the traces and logs that back it.">

<details>
<summary>Slow first start, or using Claude Desktop?</summary>
<br>

The first start downloads Onset, which can take a minute. To do that ahead of time, run:

```bash
uvx --python 3.12 --from git+https://github.com/abhishektuteja01/onset onset --help
```

For Claude Desktop, run the command above, quit the app, add this to `claude_desktop_config.json` (keep what is already there), then open it again. On a Mac the file is in `~/Library/Application Support/Claude/`, on Windows in `%APPDATA%\Claude\`. Use the full path that `which uvx` prints:

```json
{"mcpServers": {"onset": {
  "command": "/full/path/to/uvx",
  "args": ["--python", "3.12", "--from", "git+https://github.com/abhishektuteja01/onset", "onset", "mcp"]
}}}
```

</details>

<br>

## Run the trained model

The weights are on Hugging Face: [abhishektuteja/onset-9b](https://huggingface.co/abhishektuteja/onset-9b). You need Linux and an NVIDIA GPU with 32 GB of memory or more. It peaked at about 24 GB in my test, so a 24 GB card is borderline.

Start the model:

```bash
uv venv --python 3.12 vllm-env
uv pip install --python vllm-env/bin/python --torch-backend=cu129 \
  https://github.com/vllm-project/vllm/releases/download/v0.32.0/vllm-0.32.0+cu129-cp38-abi3-manylinux_2_28_x86_64.whl
source vllm-env/bin/activate
vllm serve Qwen/Qwen3.5-9B --enable-lora --max-lora-rank 16 \
  --lora-modules qwen35-9b-grpo=abhishektuteja/onset-9b \
  --max-model-len 65536 --max-num-seqs 8 --language-model-only --gdn-prefill-backend triton \
  --enable-auto-tool-choice --tool-call-parser qwen3_coder --reasoning-parser qwen3
```

When it says it is ready, open a second terminal:

```bash
git clone https://github.com/abhishektuteja01/onset && cd onset
uv sync
uv run onset app --case fake-1        # a made-up incident
uv run onset app --case re2-ob-0001   # a real one, downloaded once
```

<br>

## What I built

| | |
|---|---|
| **Fair test** | Realistic alerts, checked for leaks |
| **Model training** | Fine-tuning and GRPO on one H200 GPU |
| **On-call app** | LangGraph, with human approval |
| **MCP server** | Lets any Claude chat investigate |
| **Tracing** | OpenTelemetry and Langfuse |
| **CI checks** | Fail on leaks and changed scores |

<br>

## Limits

- The newest Claude models are more accurate: Opus 5.6 is about 8 points ahead, Sonnet 5.6 about 5.
- It names the right service in 89% of runs, but the right type of fault in only 59%.
- It has only seen saved incidents from three demo systems, not live ones.
- On the one system it never trained on, it improved from 74% to 88%, but that missed the strict bar I set beforehand.

<br>

[The full story](docs/writeup.md) · [Full results and how to run it](PROJECT.md) · [Design decisions](DECISIONS.md) · [MIT license](LICENSE)

<sub>Built on [RCAEval](https://github.com/phamquiluan/RCAEval) by Luan Pham. Incidents: [CC BY 4.0](https://doi.org/10.5281/zenodo.14590730), changed by Onset.</sub>
