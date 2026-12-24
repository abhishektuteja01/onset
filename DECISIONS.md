# Decisions

These are the choices that shape how Onset works or how it is measured, and why we made them. Routine fixes, settings and setup details do not go here.

Keep this file current. When a decision changes, edit its entry. When it no longer applies, delete the entry. Git keeps the history.

Each entry gives:
- the date of its last change and its status: **accepted** (in force) or **planned** (agreed, not built yet);
- the decision;
- a one-line reason;
- what we turned down;
- the evidence, when there is any.

## D-001: The problem is on-call root-cause analysis for microservices
- 2026-11-23 · accepted
- Decision: build an agent that names the service where an outage started, and the kind of fault, from an alert and telemetry.
- Why: AI SRE agents became real products in 2026, and code can check the answers, which makes evals and RL possible.
- Instead of: a spreadsheet-audit agent (weak headline), a memory-deletion environment, an MCP gateway red team, another RAG project.

## D-002: RCAEval is the benchmark, starting with RE2-OB
- 2026-11-23 · accepted
- Decision: use RCAEval (MIT). Start with RE2 Online Boutique (90 cases), then RE2 Sock Shop and Train Ticket.
- Why: 735 labelled incidents with metrics, logs and traces, plus tools and an MCP server to compare against.
- Instead of: live-cluster benchmarks such as AIOpsLab and ITBench, which are slower and cost more to run many times for RL.

## D-003: On-call mode hides the fault start and crops the window
- 2026-11-23 · accepted
- Decision: on-call views drop `inject_time` and `standard_window` and cut telemetry to [alert − 8..10 min, alert + 0.5..2 min]. The files themselves are cropped, not only what the tools return.
- Why: in 88 of 90 cases the fault starts at the exact middle of the metrics file, so dropping the two fields still leaks it.
- Instead of: deleting the fields only, or shifting the start by a fixed offset.
- Evidence: `uv run onset audit` (`onset/env/audit.py`).

## D-004: One candidate list for every case
- 2026-11-23 · accepted
- Decision: every view uses the union of all cases' candidate services and indicators.
- Why: each case's own list holds 59 to 67 of the 76 indicators and changes with the case, so it can hint at the answer.
- Instead of: RCAEval's per-case lists.

## D-005: Alerts come from a user-facing rule, else a detector that names no service
- 2026-12-10 · accepted (detector built and entry service set per system on 2026-12-10)
- Decision: a Prometheus-style rule on the system's entry service (set per system in `[systems]`: `frontend`, `front-end`, `ts-ui-dashboard`), p90 latency and error rate, pages first. A missing latency column stops the build; a missing error column means no errors were recorded. When that rule never fires, a system-wide detector pages without naming a service: it fires when at least 2 services each have a metric more than 3 sd (either way) from its first-5-minute baseline, on 2 checks a minute apart. If neither fires, the case has no page and is left out of on-call scoring, with the count reported. Firings before the fault are skipped but counted. A late page that leaves the fault start outside the window is kept and tagged `onset_in_window`. Results are reported separately for the two kinds of page.
- Why: cpu, disk and socket faults raise frontend latency only 1.06–1.21x, so users feel nothing. Counting services, not metrics, stops one service's cpu, mem and socket from paging alone. Mean and sd match the user-facing rule and share nothing with BARO's scoring. Settings are fixed by principle, never tuned on these cases. Any fix that uses the true start to shape the page or window would leak it.
- Instead of: per-service resource alerts (they name the answer), dropping the quiet faults (loses half the fault types), a random-delay fallback page (pilot), counting metrics (A), robust median/IQR stats (same as BARO), or a learned detector (needs tuning data).
- Evidence: PROJECT.md section 7.

## D-006: Claude runs through `claude -p` with a clean setup
- 2026-11-23 · accepted
- Decision: each case runs in its own `claude -p` process, in an empty temp folder, with `--setting-sources ""`, `--tools ""`, `--strict-mcp-config` and `--allowedTools mcp__rcaeval`.
- Why: it uses the subscription with no API key. A positive control showed that `--setting-sources ""` keeps the global CLAUDE.md out of the agent.
- Instead of: RCAEval's `--bare` preset (needs `ANTHROPIC_API_KEY`), or running cases inside one session (shared context).
- Evidence: `onset/agents/claude.py` (`claude_cmd`).

## D-007: Baselines are BARO, a no-telemetry prior and RCAEval's reference loop
- 2026-12-17 · accepted
- Decision: every results table includes BARO and the prior next to the frontier models. RCAEval's reference agent gets no row of its own: every local-model row already runs its loop, tools and prompt (v2), adapted for on-call (pivot instead of inject time) and with three named fixes: retries after a rejected submit, a forced submit when the context is full, and reasoning passed back to the server.
- Why: they show how much plain statistics, guessing from the 5-service pattern, and a simple tool loop already score. The reference agent as shipped needs `inject_time`, which every view drops, so a "pure" on-call number cannot exist. The prior ranks the train split's most frequent root causes first, then the other candidates in a per-case seeded random order; a system with no train cases (TT) gets a uniform guess.
- Instead of: comparing only against other LLMs; a separate run of the unfixed loop, which would only measure the fixes.

## D-008: The small model is Qwen3.5-9B, thinking off, with LoRA
- 2026-12-11 · accepted (step 7 bake-off)
- Decision: train Qwen3.5-9B with LoRA adapters, thinking off. Picked on dev cases only, all 4 candidates served the same way (vLLM 0.32, 64k context, each model card's sampling, our own tool loop with 2 retries after a rejected final submit).
- Why: on 57 on-call dev cases × 3 runs it scores 0.50 AC@1 vs 0.43 for Qwen3-4B-Instruct-2507 (paired gap +0.08, 95% CI −0.05 to +0.21, so within the margin), but it is clearly ahead where training needs it: AC@3 0.73 vs 0.50 (+0.23 [+0.14, +0.32]), oracle AC@1 0.71 vs 0.48, and 100% of its correct answers are supported vs 81%. GRPO learns only from answers the model sometimes reaches, and the evidence-gated reward pays only for supported ones. Gemma 4 E4B (0.37, −0.14 vs 9B) and Qwen3.5-4B (0.35, 1 run) are clearly behind. Thinking on added +0.04 [−0.05, +0.14] for 1.4× the time.
- Re-checked in step 10 with the D-014 tools and D-015 prompt (57 on-call dev cases × 3 runs, paired): thinking on scores AC@1 0.78 vs 0.78 (+0.00 [−0.05, +0.06]) and AC@3 0.90 vs 0.87 (+0.04 [+0.00, +0.08]), for 1.9× the time and output tokens (52 s vs 28 s). Thinking stays off.
- Instead of: Qwen3-4B, which the "smaller model within the margin wins" rule picked on on-call AC@1 alone; the cost is about 6× more GPU time per run (32 s vs 5 s), so RL is slower.

## D-009: Training is SFT first, then GRPO with an evidence-gated reward
- 2026-11-23 · planned
- Decision: SFT on Opus and Haiku runs from training cases that are correct and supported, then GRPO with TRL's `environment_factory`.
- Why: SFT means RL does not start from broken runs, and tying the reward to evidence means lucky guesses earn nothing.
- Instead of: RL from scratch, or DPO on preference pairs.

## D-010: The app uses LangGraph; training uses a plain loop
- 2026-12-23 · accepted (step 14)
- Decision: the on-call app is a LangGraph graph over the same MCP tools. Training and evals use a plain loop with no framework.
- Why: LangGraph is a common agent framework in production, and keeping it out of training keeps the environment simple.
- Instead of: LangGraph everywhere, or no framework at all.

## D-011: Two ablation arms split the on-call drop into its causes
- 2026-12-10 · accepted
- Decision: `exact` gives the true start but only the on-call window. `widedelay` places the page at the true start plus a random 1–8 min, with the window starting 10–12 min before the page. Both run on the on-call cases, draw from their own random stream, and are compared with oracle and on-call on the cases all four share.
- Why: the on-call drop mixes hiding the start, seeing less data, and a guessable page delay (15 of 19 real pages land 122–193 s after the fault). Each arm removes one cause.
- Instead of: adding a random wait on top of the real page (only lengthens delays, so the "about 2.5 min" guess still mostly works), or tuning the detector to spread its delays (can't set the range).

## D-012: The split holds out all of Train Ticket plus one repeat per cell of OB and SS
- 2026-12-10 · accepted
- Decision: `configs/split.toml`, written once by `onset split`. In RE2-OB and RE2-SS each (fault, service) cell's 3 repeats go one each to test, dev and train (seed 0). All 90 RE2-TT cases are test. Cases that already had a run (the 20 pilot OB cases) can't be test. Test totals 150, dev 60, train 60. Train feeds SFT and GRPO; dev is for the bake-off, error analysis and "good enough?" checks; test is read once per model.
- Why: two numbers. Seen systems show whether training helps; Train Ticket, which faults 5 services no other system does, shows whether the skill carries over. The gap between them measures the 5-service shortcut.
- Instead of: Train Ticket alone as test (can't tell "new system" from "harder system", and a 4B model may score near zero there), or one repeat per cell in every system (train and test fault the same services, so the shortcut inflates the score).

## D-013: Evidence check v1 grades what the run saw of the root's own data
- 2026-12-10 · accepted
- Decision: an answer is supported when, before submitting, the run pulled the root's own data and it shows a change. `get_metric` on a root metric counts when the best split of the returned series moves at least 5 sd of its before part, wherever the pivot was. `trace_summary` rows whose service is the root (filtered or not) count when p90 latency or error rate moves 1.5x up or down (|log ratio|). `rank_anomalies` and `search_logs` are not evidence. Runs with no saved tool results get unknown, not unsupported. Settings in `[evidence]`.
- Why: the GRPO reward gates on it, so it must be cheap, the same every time, and not credit a guess read off a ranking.
- Instead of: a percent change of the before/after means at the pivot (called a clear 32 → 47 cpu step "no change", and missed a spike that ended before the pivot); log groups (masking leaves ids in, so 114 of 200 saved groups show 0 → n by chance); an LLM judge of the reasoning (costs, noisy, needs its own check).
- Evidence: blind hand check of 10 pilot runs (3 correct-unsupported, 4 correct-supported, 3 wrong answers that looked at the root): 9 of 10 agree; the one disagreement was root trace rows the labeller missed, and on review they agreed with the check. The same check on 10 Train Ticket test runs (5 backed, 5 not): 9 of 10 agree, with the same kind of miss, and 10 of 10 on review. Known gap: a delay at the root shows on its callers' spans (`checkoutservice → CurrencyService/Convert` 4 → 204 ms), which v1 does not count.

## D-014: Agent tools rank metrics by the baseline's own range and see p50 trace jumps
- 2026-12-18 · accepted (step 9)
- Decision: `rank_anomalies(metrics)` scores each series as (peak after the pivot − baseline median) ÷ max(baseline range, 0.2 × |median|, 0.001), with the baseline running from the window start to 180 s before the pivot, and also returns `by_service` (each candidate service's best series). `trace_summary`'s `change` takes the larger of the p50 and p90 ratios. `get_metric` says `before_pivot`/`after_pivot`. The BARO baseline keeps plain BARO scoring (`OnCallToolkit.baro`). Settings in `[tools]`; picked offline on the train split, confirmed on dev.
- Why: error analysis of 684 dev on-call runs: BARO-scored near-flat series that burst in normal times (`redis_diskio`, `session-db_diskio`, 10k–40k) topped the ranking and buried slow faults; with the root's fault metric in the ranking's top 5 Opus and Haiku score 0.97, with it missing 0.58 and 0.21. Offline, the root service comes first in the new ranking in 0.79 of train and 0.70 of dev on-call cases (BARO 0.37 / 0.30), and in wide delay (page 1–8 min after the fault) 0.56 / 0.49 (BARO 0.25 / 0.26), so the gain is not only the alert-delay prior; with no margin it is 0.47 / 0.42 on-call.
- Instead of: BARO scores plus flags (agents follow the order, which would not change); prompt rules (the prompt already says not to trust one ranking; Sonnet ignores it); a per-case baseline (would need the fault start).

## D-015: The prompt asks for a check of the top suspect's own data before submit
- 2026-12-18 · accepted (step 9)
- Decision: a step before submit: pull the top-ranked service's own data with `get_metric` or `trace_summary(service=...)`, check it shows the fault, move to the next suspect if not, and cite that call in the reasoning. Every agent gets it.
- Why: with the D-014 tools Sonnet read its answer off the ranking: 31% of its correct dev answers were backed by the root's own data. With the step: 80%, and correct-and-backed +0.44 [+0.35, +0.55] (paired, 57 dev cases, 3 runs); AC@1 +0.04 [−0.01, +0.08]. Opus, Haiku and Qwen3.5-9B already checked: change within ±0.02, no interval clear of zero.
- Instead of: rejecting a submit until the top candidate's data was pulled (a rule, not advice, and easy to satisfy with a token pull); a general warning not to trust the ranking (already in the prompt; Sonnet ignored it).

## D-016: SFT data is train-split teacher runs, correct and supported, as the student's own loop transcript
- 2026-12-20 · accepted (step 10)
- Decision: Haiku and Opus run on train cases only, on-call and wide delay, over view variants (`--seed K`: a new page phase, window and wide delay per case; seed 0 is the plain view). Claude runs save `--output-format stream-json`. `onset sft-data` keeps a run when the root service is at rank 1, evidence check v1 passes, the submit was accepted, and it took at most `[local] max_steps` turns; it rewrites it as the exact message list `onset/agents/loop.py` sends (tool text unchanged, calls grouped per turn as Claude made them, nothing after the accepted submit). Claude's thinking blocks are dropped. Settings in `[sft]`.
- Why: SFT teaches what it is shown, so the transcript must match what the student sees when it runs; a correct answer without the root's own evidence would teach guessing off the ranking. Thinking is dropped because the student runs thinking off (D-008), and `claude -p` gives none to learn from: 12 of 12 smoke runs had thinking blocks, 11 empty (signature only) and 1 a short summary.
- Instead of: rebuilding runs from `calls.jsonl` (no text between calls, no grouping of calls into turns); repeat runs on one view (only sampling varies); keeping correct answers without the evidence check.

## D-017: LoRA SFT trains each assistant turn as the model writes it at inference, at most 8 rows per case
- 2026-12-21 · accepted (step 11)
- Decision: `onset sft-train` renders each transcript with the base model's own chat template (tools included, thinking off, tool arguments as dicts like vLLM) and puts the loss only on each assistant turn's text after the generation prompt, through its end-of-turn token. It refuses a template that renders a turn differently once it is history (all 643 Qwen3.5-9B rows pass). Rows over `max_len` are dropped, never cut. At most `cap_per_case` rows per case, taken in turn from each (teacher, mode); the 3 cases short of 8 were topped up with Haiku seeds 4–7. `val_cases` train cases are held out whole; validation loss picks the epoch, and dev judges the adapter once. LoRA on the language layers only (full attention, linear attention, MLP; no vision tower). Plain `transformers.Trainer` + PEFT. Settings in `[sft.train]`.
- Why: SFT teaches the tokens it is shown, so a turn must be trained exactly as vLLM will prompt for it; training on tool results would teach the model to write them. Easy cases had 12 rows and the hardest 1, so without a cap the model learns mostly easy cases. Holding out whole cases keeps the same incident (under another seed) from showing in both sets.
- Evidence: 57 on-call dev cases × 3 runs, paired with the base 9B: AC@1 0.78 → 0.88 (+0.11 [+0.05, +0.18]; 10 cases better, 0 worse), correct and supported 0.77 → 0.87, at 9 calls and 5 s a run vs 25 and 24 s. Validation loss 0.352 → 0.320 → 0.314 over 3 epochs. Dev cases share (fault, service) cells with train (D-012), so transfer to a new system is a test-split question.
- Instead of: TRL `SFTTrainer` (its assistant-only loss needs `{% generation %}` tags that Qwen3.5's template lacks; once rendering and masking are ours it adds nothing, and TRL stays for GRPO); training on every token; no cap (643 rows, uneven); a cap of 6 (337 rows, half the data thrown away).

## D-018: GRPO trains the SFT adapter on-policy over the eval tools, on the train pairs where the probe disagreed
- 2026-12-21 · accepted (step 12)
- Decision: `onset grpo-train` continues the SFT LoRA with TRL 1.20 `GRPOTrainer` and colocated vLLM on one H200. `environment_factory` exposes the eval tools over `OnCallToolkit`; TRL renders `TOOL_SPECS` exactly, and tool results go back as the eval loop's JSON. Reward per rollout: 1.0 for the right service at rank 1, 0.3 in the top 3, +0.2 for the right fault type, all zeroed if evidence check v1 does not back the service; −0.01 per call over 15; no submit earns 0. The reward table holds train cases only (`grpo-table`). The rollout ends at the accepted submit, as in eval. Rollouts sample with eval's temperature/top_p/top_k but no presence penalty, and the vLLM-vs-trainer mismatch is corrected per token (truncated IS, cap 2). Prompts: 8 train view seeds (8–15) × 2 modes, kept only for the 45 (case, mode) pairs whose 8 probe runs (SFT adapter, seed 8) earned different rewards: 347 prompts over 32 cases. Val: the 5 cases SFT held out, seed 8. 8 rollouts per prompt, 8 prompts a step, lr 5e-6, no KL. Settings in `[grpo]`.
- Why: GRPO learns only from groups whose rewards differ; the probe found 69 of 114 pairs already at a constant reward, so training on them spends 60% of the rollouts on zero gradient. A penalty in sampling makes vLLM's logprobs differ from the trainer's, and TRL's default sequence-level correction multiplies that over ~1000 tokens: in the first smoke run it scaled the loss by 0.006. Ending at the submit keeps post-submit turns out of the loss, where each repeat would carry the whole rollout's advantage.
- Evidence: 57 on-call dev cases × 3 runs, paired with the SFT adapter: AC@1 0.88 → 0.94 (+0.05 [+0.02, +0.10]; 6 cases better, 0 worse), correct and supported 0.87 → 0.94, every correct run backed, 8 calls a run. Train reward 0.90 → 1.07 over 200 steps (13.4 H200-hours). In the first smoke run the sequence-level correction scaled the loss by 0.006; with the fix the per-token gap is 0.006 and the gradient norm ~0.18. Validation saturated (1.18 of 1.2 from step 40), so it cannot pick a checkpoint; the final adapter is used.
- Instead of: all 114 pairs (most groups give no signal); server mode on 2 GPUs (twice the GPU time, needed only if colocate ran out of memory: it did not); presence penalty in rollouts with sequence-level IS (gradient ~150× smaller); a KL term (the adapter starts from SFT and the evidence gate already guards against guessing).

## D-019: The final exam is pre-registered, and the app runs the SFT + GRPO 9B
- 2026-12-23 · accepted (step 13)
- Decision: the test-split comparisons are written in `configs/compare_test.toml` and committed before the trained models' test runs; anything not listed there is exploratory. Primary: SFT + GRPO 9B vs base 9B, on-call AC@1, on all cases and on Train Ticket alone; a pass needs the two 95% CIs not to overlap (the phase 3 bar), and the paired gap is reported beside it. `onset compare` averages each case's runs, then bootstraps over cases (10,000 draws). The app model is the cheapest one whose on-call AC@1 is not clearly below the best (the paired CI against the top model includes 0); local models are costed as GPU-seconds per run at an H200 price in `[compare]`, shown at two prices.
- Why: a final number read after the fact can always find a slice that looks good, so the list and the bar come first. Resampling runs instead of cases would count repeats as new evidence and narrow the CIs.
- Evidence: 147 on-call test cases × 3 runs: SFT + GRPO 9B 0.89 [0.85, 0.93] vs base 0.77 [0.70, 0.83] (pass; paired +0.13 [+0.08, +0.18]); TT alone +0.13 [+0.07, +0.20] but CIs touch at 0.822 (fail). It ties Haiku (−0.005 [−0.04, +0.03]) and Opus (−0.02 [−0.06, +0.01]) at about $0.001 a run vs $0.007 and $0.145, so it is the app model.
- Instead of: a paired CI clear of zero as the bar (looser than the plan promised); ad-hoc scripts per comparison (not re-runnable for the write-up); the highest score regardless of cost (Opus, 100× the cost per run for a gap whose CI includes 0).

## D-020: The app graph wraps the eval loop, and confidence comes from run agreement and the evidence check
- 2026-12-23 · accepted (step 14)
- Decision: `onset app` is a LangGraph graph `intake → investigate ×3 (parallel) → verify → note → review`. Each investigate is one unchanged `loop.run_case` (or `claude -p`) run, so the model sees its training and test inputs. verify takes the runs' most common top service (a run with no submit counts against agreement) and applies evidence check v1's rule to it, with the pick as the root. When the runs are not unanimous or the pick's own data shows no change, 2 more runs go out once. The note's evidence lines are computed from tool results on the pick's own data, never from the model's text; confidence is the dev accuracy of the (agreement, verified) bucket (`onset app-calibrate`, dev only); the next step comes from a table keyed by indicator. A human approves the note (`interrupt`) before it is posted; a SQLite checkpointer lets a stopped thread resume.
- Why: the step 13 score holds only for the inputs it was measured on; agreement plus a data check is cheap at $0.001 a run and can be calibrated, unlike the model's own stated certainty.
- Instead of: LangGraph's prebuilt ReAct agent running the tools (new message and tool format, so 0.89 no longer applies); fixed triage nodes (furthest from training); one run with self-reported confidence.
- Evidence: dev, qwen35-9b-grpo, 57 cases × 3 runs: all agree + verified 54 cases, 0.96 right; majority + verified 3 cases, 0.33. Other buckets have no dev cases, so they show "unknown".

## D-021: The CI gate blocks on leaks, any changed grade, or a changed exam, and runs no model
- 2026-12-23 · accepted (step 15)
- Decision: `onset gate` runs on every push to `main` and every pull request. (1) Leaks: the real view code builds four fake incidents and the leak audit must pass, including that the fault's spot in the window varies. (2) Replay: 171 saved dev runs of the GRPO 9B must get exactly the grades in `tests/replay/grades.json`. (3) Exam: prompts, tool list and tool results on the fake incidents must match `tests/replay/exam.json`. Intended changes go through `--update` (scoring) or `--pack` (exam, after re-running the baselines), so they show in the diff. The replay file carries the answers of its 57 dev cases; only eval code reads it, and it never goes to the cluster.
- Why: saved runs cannot react to a prompt or tool change, so replay alone tests only the scorer; the exam check enforces "re-run baselines after changing prompt or tools". Exact grades, not the average: a too-generous scorer raises the score, and two opposite changes cancel out.
- Instead of: replay score only, blocking on a drop (the original plan); live Haiku runs per pull request (cost, an API key, and too few cases to block on).

## D-022: People install a second MCP server; the eval server stays as it is
- 2026-12-23 · accepted (step 15)
- Decision: `onset mcp` lets a chat open cases with `list_cases` and `open_case`, then use the same tools. It opens only the four fake incidents (built at start, so it works with no data) and dev on-call views, matched by exact id against the frozen split. After `submit` it adds evidence check v1's verdict on the run's own pick, never right or wrong, and no confidence number. Its runs go to `runs/mcp/` and are never scored.
- Why: the eval server takes one case at launch so an agent cannot switch; a person needs to switch. A separate server leaves the tools and replies the baselines saw unchanged. Test cases stay closed so nobody tunes on them by hand.
- Instead of: installing the eval server with a fixed case (a restart per case); a one-click Desktop bundle (Desktop only, and still needs the data); a confidence score (calibrated on three runs of the 9B, not one Claude chat).

## D-023: The app writes its own OpenTelemetry spans to a file, then sends them
- 2026-12-23 · accepted (step 15)
- Decision: `onset app` traces its graph steps, model calls and tool calls with OpenTelemetry. Model and tool calls are wrapped from outside, so the loop and the model's requests stay the same. Spans go to `runs/app/<thread>/trace.jsonl` first; at the end the unsent ones are posted to the address in `.env.tracing` (Langfuse). One thread is one trace, its id made from the thread name. A failed write or send never blocks the note. Values are cleaned of local folders and the user name.
- Why: cluster runs can be traced without putting keys on the cluster, and the viewer can be swapped.
- Instead of: Langfuse's LangGraph plugin (cannot see inside our loop, ties the app to one viewer); live sending only (keys on the cluster).
- Limits: a Claude run is one block, since Claude Code runs its loop. After a hard kill the first half's top block is missing, so its steps show without a parent.

## D-024: Anyone can install the MCP server with one command, and real cases download one at a time
- 2026-12-23 · accepted (step 15)
- Decision: Onset installs as a package with `uvx` from GitHub: RCAEval is a git dependency at a fixed commit, the settings travel inside the package, and an installed copy writes to `~/.onset`. The 57 dev on-call cases are zips on a GitHub release; `onset mcp` downloads one when it is first opened and keeps it only if it matches the SHA-256 in `configs/cases.json`. `onset pack-cases` takes only ids in the frozen dev split and stops on any file or task field it does not know. CI installs the package outside the repo and solves a demo incident (`install-smoke`).
- Why: a clone plus an 8 GB download keeps people from trying it. The data is CC BY 4.0, so each zip carries the credit and what was changed.
- Instead of: committing the data (every clone slow); Hugging Face (a second place to maintain); a hosted server (running cost and security); test cases (they stay out of casual use).
