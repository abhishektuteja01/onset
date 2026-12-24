# CLAUDE.md

Onset is an on-call root-cause agent for microservices, tested without being told when the fault started. `PROJECT.md` explains how everything works and gives the build plan. `DECISIONS.md` holds the design choices that matter. Read the section you need, not the whole file.

## How to work here

- Before building any feature, give a simple design brief: what it does, how it fits the pipeline, 2–3 options with pros and cons, the pick and why, and each proposed test with the bug it guards against. Build only after the user approves the design and each test by name. Lasting choices go to `DECISIONS.md`.
- Keep the code and tests minimal and targetted, double checking what that code or test touches before changing or building anything around it. A test earns its place only if it guards a leak, how results are scored, or a rule that is easy to break silently; checks on built data belong in the leak audit, not in tests.
- Pick the best option and ask for a yes; don't hand back a menu.
- The user is learning AI engineering through this project. When you make a design choice, name it and its main trade-off in one line.
- Settings (models, paths, seeds, splits, alert rule, reward weights) live in config files or CLI flags, never inside logic.
- Tests cover edge cases and leak checks, not plain wiring. Keep them green.
- Use `uv run` for every command.
- Commits: `type(scope): what changed`, one line.

## Each session and each step

Start every session by reading "Status and next step" at the top of `PROJECT.md`. Then work one step of `PROJECT.md` §8 at a time:

1. Explain the step and its choices in plain words, with your pick.
2. The user decides.
3. Build it, following "How to work here".
4. Run it and read the results with the user.
5. Update Status, and `DECISIONS.md` if the choice qualifies (see below).
6. Ask the user to explain the step back in 2–3 sentences, and fill any gaps.

## Keep Status and DECISIONS.md lean

- Status holds only three things: what is done (one line), the next step, and open issues. Remove an item as soon as it is resolved.
- `DECISIONS.md` gets an entry only for a choice that changes how Onset works or how it is measured. Routine edits, fixes, settings and setup details don't qualify. Add the entry in the same commit as the change.
- When a decision changes, edit its entry. When it no longer applies, delete the entry. Git keeps the history.

## Rules that protect the results

1. Only scoring code opens `*.answers.jsonl`. It never reaches a prompt, a tool, the MCP server, or a folder an agent can read.
2. On-call views carry nothing that pins the fault start: no `inject_time`, no `standard_window`, no window centred on the fault, no per-case candidate lists. Run the leak audit on every new view.
3. Test cases never feed SFT data, GRPO prompts, few-shot examples or prompt tuning.
4. Every reported number states n, runs and cost. Don't claim anything from one run on a small n.
5. After changing the environment, prompt or tools, re-run the baselines on the same cases before comparing.
6. A new scorer or evidence check counts only after it agrees with a hand check on a sample of runs.

## Big batches (GPU jobs, full Claude runs)

1. Smoke test first: run 3 cases end to end and score them. Read the results before launching the rest.
2. Check before launch: `onset local-check` for vLLM, and the config saved next to the runs.
3. Make it resumable: finished runs are skipped, so a lost job or slot loses only runs in progress.
4. Short checks on `gpu-short`, long runs on `gpu`. Long batches don't depend on the laptop staying awake.
5. Stage it: spend a little on every option, then more only on the ones still in the running.

## Commands

```bash
uv sync                                                          # RCAEval comes from GitHub, pinned in pyproject.toml
uv run onset audit                  # leak audit: blind export + built views (exits 1 on a view leak)
uv run onset views                  # build oracle + on-call views (settings in configs/default.toml)
uv run onset split                  # write the train/dev/test split once; afterwards checks it is unchanged
uv run onset run --models haiku     # Claude + BARO over the views (uses the subscription)
uv run onset run --split test --batch 1/4 --modes oncall  # Claude on a split, batch K of N; --runs, --limit
uv run onset prior --split test     # no-telemetry prior from train-split counts
uv run onset score                  # grade every run, rebuild runs/onset.duckdb
uv run onset compare --plan configs/compare_test.toml   # step 13 pre-registered comparisons, paired case bootstrap
uv run onset shortcut               # alert-delay shortcut: BARO at fixed-guess pivot, agent pivot moves
uv run onset views --split dev      # views for every dev case, under views/dev/
uv run onset views --split train --seed 2 --modes oncall widedelay   # a view variant, views/train/s2/ (also on audit, run)
uv run onset sft-data               # train teacher runs → runs/sft/train.jsonl + manifest.csv (run `score` first)
uv run onset sft-train            # LoRA SFT, [sft.train] settings (GPU node; resumes in --out)
sbatch cluster/train_sft.sbatch     # same, on an H200; checkpoints in /scratch/.../ckpt/sft-lora (--out-name, --max-steps N)
uv run onset grpo-table             # train-case reward table -> runs/grpo/reward_table.json (laptop; push before GRPO)
sbatch --array=1-3%1 cluster/grpo.sbatch   # GRPO from the SFT adapter, [grpo] settings; chained 8 h slots resume in ckpt/grpo
uv run onset local-check --model X  # PASS/FAIL: vLLM on :8000 answers a tool call
uv run onset run-local --model X    # a [[local.models]] model on a split (runs/<split>/<ds>/)
sbatch cluster/run_local.sbatch X [run-local args]   # same, on a GPU node next to its own vLLM
uv run onset app-calibrate          # app confidence: dev accuracy per (agreement, verified) bucket
uv run onset app --case views/dev/oncall-re2-ob/cases/re2-ob-0001   # page -> note; --model haiku, --yes, --thread
uv run onset trace-send <thread>    # send a saved app trace to Langfuse (e.g. after `sync.sh pull app`); keys in .env.tracing
uv run onset mcp                    # installable MCP server (README): the chat opens demo and dev cases; records in runs/mcp/, never scored
uv run onset charts                 # README charts and docs/results.json from the results store; tests/test_readme.py checks the README against it
uv run onset pack-cases             # dev on-call cases -> runs/case_zips/ for a GitHub release, fingerprints -> configs/cases.json
uv run onset gate                   # CI gate: leaks, replay grades, exam; --update (scoring changed), --pack (baselines re-run)
uv run pytest                       # tests; data-dependent ones skip without views/ and runs/
```

## Gotchas

- `claude -p` agent runs must keep `--setting-sources ""`, or the user's global CLAUDE.md leaks into the agent. `--bare` needs `ANTHROPIC_API_KEY`, which is not set.
- `CaseToolkit.__init__` reads `task["inject_time"]`, which the views drop. `OnCallToolkit` sets itself up and must not call `super().__init__`.
- `data/`, `agent_tasks/` and `views/` are links to `/Volumes/General/onset-data/` on the external drive (the laptop disk is too small). Plug the drive in before any command; hard links only work within one drive, so keep all three there.
- `rcaeval-agent export --data-root X` turns the download off. Leave it out on a first export.
- Claude runs use the subscription. Full eval runs use up its limits, so run them on purpose, not as quick checks. When the limit hits, the rest of the batch fails in about 2 s each (`exit_1`, $0, no prediction); after the reset, run the same command again: it retries only the failed runs.
- Old runs are kept by renaming the folder: `<mode>-<model>@v1` (step 8 tools and prompt), `@v2` (dev, D-014 tools only); the plain name is current. `onset score` reads the model as everything after the first `-`. Filter dev results by `"set"='dev'`, not `split` (pilot runs also say `split='dev'`).
- Explorer (cluster): read `HPC.md` before any GPU work. Transfers go through the xfer node, big files through Open OnDemand; no heavy work on the login node; `/scratch` is purged monthly, so pull runs right away; IdleBot cancels a GPU job idle for 1 h.
- The phase 0 pilot scripts are gone; `git checkout phase0` restores them. `tests/test_equivalence.py` proves the package reproduces their tool results and scores.
