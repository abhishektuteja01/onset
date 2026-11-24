# Pilot results (2026-11-23)

RE2-OB, 20 cases (stratified by fault), one run each. Claude via `claude -p` (clean context, MCP tools only); Qwen3-4B-Instruct-2507 base on vLLM 0.13 (Explorer H200).

| Model | Oracle svc AC@1 | On-call svc AC@1 | Tool calls (on-call) | $/case (on-call, API-equivalent) |
|---|---|---|---|---|
| Opus | 1.00 | 0.80 | 11.2 | 0.130 |
| Haiku | 1.00 | 0.70 | 17.5 | 0.005 |
| Qwen3-4B (base) | 0.80 | 0.60 | 12.0 | local |
| Sonnet | 0.45 | 0.50 | 6.2 | 0.038 |
| BARO | 0.15 | 0.35 | - | - |

- Leak audit: inject_time sits at exactly the file midpoint (720 s of data before it) in 88/90 cases, so dropping inject_time alone is not enough; on-call mode crops the window. No log lines name the injection tool. Per-case candidate lists vary with the case; both modes use one union list.
- Alerts: frontend p90 latency / error rule fired for 11/20 (delay, loss, mem); cpu, disk and socket faults rarely move user latency, so 9/20 used a fallback detector page. Median delay 166 s.
- Evidence proxy (root service inspected before submit): every correct Haiku, Opus and Qwen on-call answer inspected the root; 5 of Sonnet's 10 correct on-call answers did not.
- Sonnet made about 5 calls and trusted `redis_diskio`, a series that spikes in most cases, despite the prompt.
- Open: the drop mixes unknown onset with less post-alert data (needs an oracle-time + cropped-window arm); n=20, single run.
