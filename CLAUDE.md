# CLAUDE.md

Onset is an AI on-call agent. It gets an alert and finds which service caused the outage. It is never told when the fault began.

If the user is new here, help them try it first, then explain how it works. Use plain words.

## Try it (no data or GPU needed)

```bash
uv sync
claude mcp add onset -- uv run onset mcp
```

Restart Claude Code and ask: "Investigate fake-1 with onset." There are four made-up incidents. The 57 real ones each download when first opened.

## Check that it works

```bash
uv run pytest       # tests that need the full data are skipped
uv run onset gate   # checks for leaks and changed scores
```

`uv run onset --help` lists every command. Running the full experiment needs the RCAEval data and, for local models, a GPU. See "Running it" in `PROJECT.md`.

## Where to look

| To find | Read |
|---|---|
| The story, in plain words | `docs/writeup.md` |
| How it works, results, repo map | `PROJECT.md` |
| Why it was built this way | `DECISIONS.md` |
| Settings | `configs/default.toml` |

## Rules when changing code

1. Only scoring code and the leak audit read the answers (`*.answers.jsonl`). They never reach a prompt, a tool or the MCP server.
2. Nothing the agent sees may give away when the fault began. Run `uv run onset audit` after changing how cases are built.
3. Never train or tune on test cases.
4. After changing the prompt or tools, re-run the models before comparing scores.
5. Keep settings in `configs/`, and run the tests and the gate before a pull request.
