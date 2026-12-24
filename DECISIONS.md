# Decisions

The choices that shape how Onset works or how it is measured, and why. Results are in [PROJECT.md](PROJECT.md#results).

Edit an entry when the decision changes and delete it when it no longer applies. Git keeps the history. Dates are the last change to the decision.

| Topic | Decisions |
|---|---|
| The problem and the data | D-001, D-002, D-012 |
| A fair test | D-003, D-004, D-005, D-011 |
| Running and scoring agents | D-006, D-007, D-013, D-014, D-015, D-019 |
| Training | D-008, D-009, D-016, D-017, D-018 |
| App, MCP and CI | D-010, D-020, D-021, D-022, D-023, D-024 |

## D-001: The problem is on-call root-cause analysis (2026-11-23)
- **Decision:** build an agent that names the service where an outage started, and the kind of fault, from an alert and the system's data.
- **Why:** it is a real product area, and code can check the answers, which makes scoring and reinforcement learning possible.
- **Instead of:** a spreadsheet-audit agent, a memory-deletion environment, an MCP gateway red team, another RAG project.

## D-002: RCAEval's RE2 set is the benchmark (2026-11-23)
- **Decision:** use the 270 RE2 cases from Online Boutique, Sock Shop and Train Ticket.
- **Why:** labelled incidents with metrics and logs, traces on two of the three systems, and tools to build on.
- **Instead of:** live-cluster benchmarks (AIOpsLab, ITBench), which are slower and cost more to run many times.

## D-003: On-call mode hides the fault start and crops the files (2026-11-23)
- **Decision:** on-call views drop `inject_time` and `standard_window`, and the files hold only [alert − 8..10 min, alert + 0.5..2 min].
- **Why:** the fault sits at the exact middle of the metrics file in 268 of 270 cases, so dropping the two fields still leaks it.
- **Instead of:** deleting the fields only, or shifting the start by a fixed amount.

## D-004: Every case gets the same candidate list (2026-11-23)
- **Decision:** each view lists all candidate services and metrics seen across that system's cases.
- **Why:** RCAEval's own lists change with the case, so they can hint at the answer.

## D-005: Alerts come from what users feel, else from a detector that names no service (2026-12-10)
- **Decision:** a Prometheus-style rule on the website's p90 latency and error rate pages first. If it never fires, a system-wide detector pages when at least 2 services each have a metric more than 3 sd from its first 5 minutes, twice in a row. If neither fires, the case is left out of on-call scoring and counted. Alerts before the fault are skipped and counted. A late alert that leaves the fault outside the window is kept and tagged.
- **Why:** CPU, disk and socket faults raise website latency only 1.06–1.21x, so users feel nothing. The settings were fixed on principle and never tuned on these cases.
- **Instead of:** per-service alerts (they name the answer), dropping the quiet faults, a random delay, or a learned detector.

## D-006: Claude runs through `claude -p` with a clean setup (2026-11-23)
- **Decision:** one process per case, in an empty folder, with `--setting-sources ""`, `--tools ""`, `--strict-mcp-config` and only this case's MCP server allowed.
- **Why:** it needs no API key, and a test showed that `--setting-sources ""` keeps the user's own CLAUDE.md out of the agent.
- **Instead of:** `--bare` (needs an API key), or many cases in one session (they would share context).

## D-007: The baselines are BARO and a no-telemetry prior (2026-12-17)
- **Decision:** report both next to the models. RCAEval's reference agent gets no row, because every local model already runs its loop with three fixes: retries after a rejected submit, a forced submit when the context is full, and reasoning passed back to the server.
- **Why:** they show what plain statistics score, and what guessing from "only 5 services ever fail" scores.
- **Instead of:** comparing only against other language models.

## D-008: The small model is Qwen3.5-9B, thinking off, with LoRA (2026-12-20)
- **Decision:** picked on dev cases only, from four candidates served the same way.
- **Why:** on 57 cases x 3 runs it did not clearly beat Qwen3-4B at naming the service first (0.48 vs 0.43), but it was clearly ahead in the top three (0.73 vs 0.50) and backed every correct answer (100% vs 81%). GRPO can only learn from answers the model sometimes reaches. Thinking gave no clear gain for up to 1.9x the time.
- **Instead of:** Qwen3-4B (about 6x cheaper per run), Qwen3.5-4B and Gemma 4 E4B (both weaker).

## D-009: Train with examples first, then with rewards that need evidence (2026-12-21)
- **Decision:** SFT on correct and backed teacher runs, then GRPO. D-016 to D-018 give the details.
- **Why:** SFT means GRPO does not start from broken runs. Tying the reward to evidence means a lucky guess earns nothing.
- **Instead of:** reinforcement learning from scratch, or DPO on preference pairs.

## D-010: The app uses LangGraph, training uses a plain loop (2026-12-23)
- **Decision:** LangGraph runs the app's steps. Training and scored local runs use a plain loop.
- **Why:** LangGraph is common in production, and the training environment should not depend on a framework.

## D-011: Two extra views separate the causes of the on-call drop (2026-12-10)
- **Decision:** `exact` gives the true start with only the on-call data. `widedelay` puts the alert 1–8 min after the fault, with at least 2 min of normal data before it.
- **Why:** on-call mode hides the start, shows less data, and has a fairly predictable alert delay. Each view removes one of these.
- **Instead of:** adding a random wait to the real alert, or tuning the detector to spread its delays.

## D-012: The test split holds all of Train Ticket plus a third of the other two (2026-12-10)
- **Decision:** in Online Boutique and Sock Shop, the three repeats of each (fault, service) pair go one each to test, dev and train. All 90 Train Ticket cases are test. The 20 pilot cases can't be test. `configs/split.toml` is frozen.
- **Why:** it gives two numbers, one on systems the model has seen and one on a system it has not.
- **Trade-off:** dev and the seen-system test cases share (fault, service) pairs with train. Only Train Ticket shows transfer to a new system.
- **Instead of:** Train Ticket alone as test (can't tell a new system from a harder one), or one repeat per pair in every system (nothing held out).

## D-013: An answer is backed only if the run saw a change in the root's own data (2026-12-10)
- **Decision:** before submitting, the run must have pulled a metric of the root service that moves at least 5 sd, or its traces with p90 latency or error rate moving 1.5x. Ranked lists and logs do not count. Runs with no saved tool results get "unknown".
- **Why:** the training reward depends on it, so it must be cheap, repeatable, and give no credit for a guess read off a ranking.
- **Checked:** agrees with a blind hand check on 9 of 10 pilot runs and 9 of 10 Train Ticket runs. Both misses were trace rows the labeller had overlooked.
- **Instead of:** comparing averages around the pivot (missed clear steps and spikes), counting log groups (too noisy), or a language-model judge (needs its own check).

## D-014: The ranking tool scores each metric against its own normal range (2026-12-18)
- **Decision:** `rank_anomalies` scores a metric as its move after the pivot, divided by how much it moved in normal times. Normal time ends 180 s before the pivot. It also lists each service's best metric. `trace_summary` uses the larger of the p50 and p90 change. BARO keeps its own scoring.
- **Why:** nearly flat metrics that burst now and then used to top the list and bury slow faults. With the fault's metric in the top 5, Opus and Haiku scored 0.97; when the list left it out, 0.58 and 0.21. Settings were picked on train and confirmed on dev.
- **Instead of:** flags beside the old scores, a warning in the prompt (Sonnet ignored one), or a per-case baseline (needs the fault start).

## D-015: The prompt asks for a check of the top suspect before submitting (2026-12-18)
- **Decision:** every agent is told to pull the top suspect's own data, move on if it shows no fault, and cite the call.
- **Why:** Sonnet was reading answers off the ranking. Its backed share of correct answers went from 31% to 80% (57 dev cases x 3 runs), with no clear change for the other models.
- **Instead of:** rejecting a submit until the data was pulled, which a token call would satisfy.

## D-016: Training examples are correct and backed teacher runs on train cases (2026-12-20)
- **Decision:** Haiku and Opus run the train cases, on-call and wide delay, with several alert times per case. A run is kept if it is correct, backed, submitted and within the student's turn limit. It is rewritten as the exact messages the student would see. Claude's thinking is dropped.
- **Why:** the model copies what it is shown, so the format must match its own runs, and an answer without evidence would teach guessing.
- **Instead of:** repeating the same view (little variety), or keeping correct answers without evidence.

## D-017: SFT trains only the model's own turns, with at most 8 examples per case (2026-12-21)
- **Decision:** the loss covers each assistant turn exactly as the model writes it when serving, never the tool results. Rows that are too long are dropped, never cut. Five train cases are held out whole to pick the epoch. LoRA covers the language layers only, with the plain `transformers` trainer.
- **Why:** training on tool results would teach the model to make them up. Without the cap, easy cases had 12 examples and the hardest had 1.
- **Instead of:** TRL's SFT trainer (its masking needs template tags Qwen3.5 lacks), or training on every token.

## D-018: GRPO uses the scored tools, on cases where the model's attempts disagree (2026-12-21)
- **Decision:** continue the SFT adapter with TRL and vLLM on one H200. Reward: 1.0 for the right service first, 0.3 in the top three, +0.2 for the right fault type, zero without evidence, −0.01 per call over 15. Train only on (case, view) pairs whose 8 trial runs earned different rewards before the call cost: 45 of 114, less one held out for validation (`configs/grpo_pairs.json`). An attempt ends at the accepted submit. No KL term. The final adapter is used, because the validation reward reached its ceiling too early to pick one.
- **Why:** GRPO learns only from attempts that differ, and the other 69 pairs were constant apart from the call cost.
- **Lesson:** a presence penalty in vLLM's sampling, combined with TRL's default whole-sequence correction, shrank the gradient about 150x. Dropping the penalty and correcting per token fixed it.
- **Instead of:** all 114 pairs, two GPUs, or a KL term.

## D-019: The final test was written down first, and the app runs the trained 9B (2026-12-23)
- **Decision:** the comparisons and the pass bar were committed in `configs/compare_test.toml` before the trained models' test runs. A pass needs the two 95% ranges not to overlap. Runs are averaged per case, then cases are resampled. The app uses the cheapest model not clearly worse than the best.
- **Why:** a number read after the fact can always find a slice that looks good, and resampling runs instead of cases would make the ranges too narrow.
- **Result:** passed on all 147 cases, missed on Train Ticket alone. The trained 9B shows no clear gap to Haiku 5.5 or Opus 5.5 at a fraction of the cost, so the app uses it.
- **Later (2026-12-24):** Opus 5.6 and Sonnet 5.6 clearly beat the 9B (`configs/compare_5_6.toml`). Under the rule above the pick would now be Opus 5.6, at about 150 times the cost. The app still runs the 9B.
- **Instead of:** the looser paired-gap bar, or the highest score at any cost.

## D-020: The app wraps the tested loop, and confidence comes from agreement and evidence (2026-12-23)
- **Decision:** three unchanged investigations run in parallel, then the evidence check runs on the most common answer. If they disagree or the evidence is missing, two more run once. The note's evidence comes from tool results, never the model's text. Confidence is the dev accuracy of runs with the same agreement and evidence result. A person approves the note.
- **Why:** the test score holds only for the inputs it was measured on, and agreement can be checked against real accuracy, unlike the model's own stated certainty.
- **Limit:** on 57 dev cases, 54 fell in "all agree, backed" (0.96 right) and 3 in "majority, backed" (0.33). Other cases show "unknown".
- **Instead of:** LangGraph's ready-made agent (new message format, so the test score would not apply), or one run with self-reported confidence.

## D-021: The CI gate runs no model and blocks on any change (2026-12-23)
- **Decision:** it fails on a leak in four made-up incidents, on any changed grade in 171 saved dev runs, or on any change to the prompts, tools or tool results. Intended changes go through `--update` or `--pack`, so they show in the diff. The saved runs carry the answers of 57 dev cases; only scoring code reads them, and they never go to the cluster.
- **Why:** saved runs can't react to a new prompt, so the exam check forces a re-run of the baselines. Exact grades catch errors that an average would hide.
- **Instead of:** blocking only on a lower average, or live model runs on every pull request.

## D-022: People install a second MCP server (2026-12-23)
- **Decision:** `onset mcp` lets a chat pick a case from the made-up incidents and the dev cases. After a submit it says whether the evidence backs the answer, never whether it is right. Its runs are never scored.
- **Why:** the scoring server holds one case so an agent can't switch, and a person needs to switch. Test cases stay closed so nobody tunes on them.
- **Instead of:** one server for both, or a one-click Desktop bundle.

## D-023: The app writes its trace to a file first, then sends it (2026-12-23)
- **Decision:** OpenTelemetry spans for each step, model call and tool call go to `runs/app/<thread>/trace.jsonl`, then to the address in `.env.tracing`. A failed send never blocks the note. Local folders and the user name are removed.
- **Why:** cluster runs can be traced without keys on the cluster, and the viewer can be swapped.
- **Limits:** a Claude run shows as one block. After a hard kill, the first half's steps show without a parent.
- **Instead of:** Langfuse's LangGraph plugin (can't see inside the loop), or live sending only.

## D-024: One command installs the MCP server, and real cases download one at a time (2026-12-23)
- **Decision:** `uvx` installs Onset from GitHub. The 57 dev cases are zips on a GitHub release, each downloaded when first opened and kept only if it matches the SHA-256 in `configs/cases.json`. `onset pack-cases` accepts dev cases only and stops on any file or field it does not know.
- **Why:** a clone plus gigabytes of data keeps people from trying it.
- **Instead of:** data in the repo (slow clones), Hugging Face (a second place to maintain), or a hosted server (cost and security).
