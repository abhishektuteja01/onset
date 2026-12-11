"""The one command: uv run onset <audit|views|run|run-qwen|qwen-check|score|shortcut> [--config path]."""

import argparse
import json
from concurrent.futures import ThreadPoolExecutor

from onset import config


def save_config(cfg, out_dir):
    """Keep the exact settings next to the runs they produced."""
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "config.toml").write_text(config.dump(cfg))


def cmd_audit(cfg, a):
    from onset.env.audit import audit_raw, audit_views

    if a.dataset:  # audit another exported system without editing the config
        cfg["cases"]["dataset"] = a.dataset
    if a.target in ("raw", "all"):
        audit_raw(cfg)
    if a.target in ("views", "all") and audit_views(cfg):
        raise SystemExit(1)


def cmd_views(cfg, a):
    from onset.env.views import build_views
    from onset.eval.cases import pick_cases

    cases = pick_cases(cfg)
    meta = build_views(cfg, cases)
    print(f"{len(cases)} cases: {cases}")
    print(meta.describe().round(1).to_string())
    print(meta.alert_source.value_counts().to_string())


def cmd_run(cfg, a):
    from onset.agents.baro import run_baro
    from onset.agents.claude import run_case
    from onset.env.views import view_dir

    c, runs = cfg["claude"], cfg["paths"]["runs"]
    models, modes, workers = a.models or c["models"], a.modes or c["modes"], a.workers or c["workers"]
    jobs = []
    for mode in modes:
        cases = sorted((view_dir(cfg, mode) / "cases").iterdir())
        out = runs / f"{mode}-baro"
        save_config(cfg, out)
        with open(out / "preds.jsonl", "w") as f:
            for case in cases:
                f.write(json.dumps(run_baro(mode, case, cfg["baro"]["top_k"])) + "\n")
        for model in models:
            save_config(cfg, runs / f"{mode}-{model}")
            jobs += [(mode, model, case, runs / f"{mode}-{model}") for case in cases]
    order = {m: i for i, m in enumerate(models)}
    jobs.sort(key=lambda j: (order[j[1]], j[2].name, j[0]))  # each case's two modes run back to back
    print(f"{len(jobs)} claude runs", flush=True)

    def go(j):
        p = run_case(*j, timeout=c["timeout_s"])
        print(f"{p['mode']:6} {p['model']:6} {p['case_id']} {p['stop']:9} calls={p['tool_calls']:2} "
              f"top={p['ranks'][:1]} ${p['usage'].get('cost_usd') or 0:.3f} {p['usage'].get('wall_time_s')}s", flush=True)

    with ThreadPoolExecutor(workers) as ex:
        list(ex.map(go, jobs))


def cmd_run_qwen(cfg, a):
    from onset.agents.qwen import run_case
    from onset.env.views import view_dir

    q = cfg["qwen"]
    for mode in a.modes or q["modes"]:
        out = cfg["paths"]["runs"] / f"{mode}-{q['name']}"
        save_config(cfg, out)
        for case in sorted((view_dir(cfg, mode) / "cases").iterdir()):
            p = run_case(mode, case, out, q)
            if p:
                print(f"{mode:6} {q['name']} {case.name} {p['stop']:9} calls={p['tool_calls']:2} top={p['ranks'][:1]}",
                      flush=True)


def cmd_qwen_check(cfg, a):
    from onset.agents.qwen import check

    ok, detail = check(cfg["qwen"])
    print(("PASS" if ok else "FAIL") + ": " + detail)
    if not ok:
        raise SystemExit(1)


def cmd_score(cfg, a):
    from onset.eval.score import score_runs, summarize, summarize_ablation

    df = score_runs(cfg)
    df.to_csv(cfg["paths"]["runs"] / "scores.csv", index=False)
    g, by_fault = summarize(df)
    print(g.round(3).to_string())
    print("\nservice AC@1 by fault (oracle -> oncall):")
    print(by_fault.round(2).to_string())
    ab = summarize_ablation(df)
    if len(ab):
        print("\nstep 3 ablation, service AC@1 on the shared cases (n per model and page type):")
        print(ab.round(2).to_string())


def cmd_shortcut(cfg, a):
    from onset.eval.shortcut import agent_pivots, baro_pivots, summarize

    baro, piv = baro_pivots(cfg), agent_pivots(cfg)
    baro.to_csv(cfg["paths"]["runs"] / "shortcut_baro.csv", index=False)
    piv.to_csv(cfg["paths"]["runs"] / "shortcut_pivots.csv", index=False)
    a, b = summarize(baro, piv)
    print("(a) BARO service AC@1 on the on-call view, by pivot:")
    print(a.round(2).to_string())
    print("\n(b) agent pivot moves vs true start and fixed guess (seconds):")
    print(b.round(2).to_string() if len(b) else "no pivot moves in runs/")


def main(argv=None):
    ap = argparse.ArgumentParser(prog="onset", description=__doc__)
    ap.add_argument("--config", help="settings file (default: configs/default.toml)")
    sub = ap.add_subparsers(dest="cmd", required=True)
    au = sub.add_parser("audit", help="leak audit: the blind export (raw), the built views, or both")
    au.add_argument("--target", choices=["raw", "views", "all"], default="all")
    au.add_argument("--dataset", help="exported dataset to audit, e.g. re2-ss (default: [cases] dataset)")
    sub.add_parser("views", help="build the oracle and on-call views")
    r = sub.add_parser("run", help="run Claude models and BARO over the views")
    r.add_argument("--models", nargs="+")
    r.add_argument("--modes", nargs="+")
    r.add_argument("--workers", type=int)
    q = sub.add_parser("run-qwen", help="run Qwen through the vLLM tunnel")
    q.add_argument("--modes", nargs="+")
    sub.add_parser("qwen-check", help="one tool-call request to the vLLM server: PASS or FAIL")
    sub.add_parser("score", help="grade every run, write runs/scores.csv")
    sub.add_parser("shortcut", help="how much the alert delay gives away: BARO pivots and agent pivot moves")
    a = ap.parse_args(argv)
    cfg = config.load(a.config)
    {"audit": cmd_audit, "views": cmd_views, "run": cmd_run, "run-qwen": cmd_run_qwen,
     "qwen-check": cmd_qwen_check, "score": cmd_score,
     "shortcut": cmd_shortcut}[a.cmd](cfg, a)


if __name__ == "__main__":
    main()
