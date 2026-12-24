"""The one command: uv run onset <command> [--config path]."""

import argparse
import json
import os
import shutil
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor

from onset import config


def save_config(cfg, out_dir):
    """Keep the exact settings next to the runs they produced."""
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "config.toml").write_text(config.dump(cfg))


def split_sets(cfg, split, datasets=None, seed=None):
    """(dataset, scoped settings, case ids) for each system with cases in this split; seed picks a view variant."""
    ids = config.load_split(cfg)[split]
    return [(ds, config.scoped(cfg, split, ds, seed), ids[ds]) for ds in datasets or ids if ids.get(ds)]


def cmd_audit(cfg, a):
    from onset.env.audit import audit_raw, audit_split, audit_views

    if a.split:  # a split's views, every system in it
        bad = [p for ds, c, _ in split_sets(cfg, a.split, a.dataset and [a.dataset], a.seed)
               for p in audit_views(c, a.modes)]
        if bad:
            raise SystemExit(1)
        return
    if a.dataset:  # audit another exported system without editing the config
        cfg["cases"]["dataset"] = a.dataset
    if a.target in ("raw", "all"):
        audit_raw(cfg)
    bad = a.target in ("views", "all") and audit_views(cfg)
    bad = (a.target in ("split", "all") and cfg["paths"]["split"].exists() and audit_split(cfg)) or bad
    if bad:
        raise SystemExit(1)


def cmd_split(cfg, a):
    from onset.eval.split import build_split, seen_cases, to_toml

    path = cfg["paths"]["split"]
    if path.exists():  # frozen: only check that the settings still rebuild the same file
        same = to_toml(build_split(cfg, config.load_split(cfg)["seen"])) == path.read_text()
        print(f"{path.name} is frozen; settings {'rebuild it unchanged' if same else 'NO LONGER rebuild it'}")
        if not same:
            raise SystemExit(1)
        return
    split = build_split(cfg, seen_cases(cfg))
    path.write_text(to_toml(split))
    print(f"wrote {path} ({len(split['seen'])} seen cases kept out of test)")
    for k in ("test", "dev", "train"):
        print(f"  {k:5}", {ds: len(v) for ds, v in split[k].items()})


def cmd_views(cfg, a):
    from onset.env.views import MODES, build_views
    from onset.eval.cases import pick_cases

    if a.split:  # every case of the split, per system, under views/<split>/
        sets = split_sets(cfg, a.split, a.dataset and [a.dataset], a.seed)
    else:  # the pilot cases, under views/
        sets = [(cfg["cases"]["dataset"], cfg, pick_cases(cfg))]
    for ds, c, cases in sets:
        meta = build_views(c, cases, tuple(a.modes or MODES))
        print(f"{ds}: {len(cases)} cases")
        print(meta.alert_source.value_counts().to_string())


def cmd_run(cfg, a):
    from onset.agents.baro import run_baro
    from onset.agents.claude import run_case
    from onset.env.views import view_dir
    from onset.eval.split import batch

    c = cfg["claude"]
    models, modes, workers = a.models or c["models"], a.modes or c["modes"], a.workers or c["workers"]
    jobs = []
    if a.split:  # a split's views, per system; runs/<split>/<ds>/<mode>-<model>/r<k>/<case>
        sets = split_sets(cfg, a.split, a.dataset and [a.dataset], a.seed)
        picked = batch({ds: ids for ds, _, ids in sets}, *a.batch, cfg["cases"]["seed"]) if a.batch else None
    else:  # the pilot cases: runs/<mode>-<model>/<case>
        sets, picked = [(cfg["cases"]["dataset"], cfg, None)], None
    for ds, sc, _ in sets:
        runs = sc["paths"]["runs"]
        for mode in modes:
            cases = sorted((view_dir(sc, mode) / "cases").iterdir())
            out = runs / f"{mode}-baro"
            if not (a.split and (out / "preds.jsonl").exists()):  # BARO: every case of the view, once per split
                save_config(cfg, out)
                part = out / "preds.part.jsonl"   # renamed when complete: a stopped pass must not look finished
                with open(part, "w") as f:
                    for case in cases:
                        f.write(json.dumps(run_baro(mode, case, cfg["baro"]["top_k"])) + "\n")
                os.replace(part, out / "preds.jsonl")
            if picked is not None:
                keep = set(picked[ds])
                cases = [x for x in cases if x.name in keep]
            if a.cases:
                cases = [x for x in cases if x.name in a.cases]
            cases = cases[: a.limit]
            for model in models:
                save_config(cfg, runs / f"{mode}-{model}")
                if a.split:
                    jobs += [(mode, model, case, runs / f"{mode}-{model}" / f"r{r}")
                             for r in range(1, a.runs + 1) for case in cases]
                else:
                    jobs += [(mode, model, case, runs / f"{mode}-{model}") for case in cases]
    order = {m: i for i, m in enumerate(models)}
    jobs.sort(key=lambda j: (order[j[1]], j[2].name, j[0]))  # each case's two modes run back to back
    print(f"{len(jobs)} claude runs", flush=True)

    def go(j):
        p = run_case(*j, timeout=c["timeout_s"])
        print(f"{p['mode']:6} {p['model']:6} {p['case_id']} {p['stop']:9} calls={p['tool_calls']:2} "
              f"top={p['ranks'][:1]} ${p['usage'].get('cost_usd') or 0:.3f} {p['usage'].get('wall_time_s')}s", flush=True)
        return p.get("failed", False)

    with ThreadPoolExecutor(workers) as ex:
        failed = sum(ex.map(go, jobs))
    if failed:
        print(f"{failed} run(s) failed (failed.json, no prediction); run the same command again to retry them")


def cmd_prior(cfg, a):
    from onset.env.views import view_dir
    from onset.eval.prior import write_prior

    train = config.load_split(cfg)["train"]
    for ds, sc, _ in split_sets(cfg, a.split, a.dataset and [a.dataset]):
        for mode in a.modes:
            cases = sorted(d.name for d in (view_dir(sc, mode) / "cases").iterdir())
            services = json.loads((view_dir(sc, mode) / "cases" / cases[0] / "task.json").read_text())["candidate_services"]
            out = write_prior(sc, train.get(ds, []), cases, mode, services)
            print(f"{ds} {mode}: {len(cases)} cases, {len(train.get(ds, []))} train cases -> {out}")


def cmd_run_local(cfg, a):
    from onset.agents.local import model_cfg, run_all
    from onset.env.views import view_dir

    local = {**cfg["local"], "api_base": a.api_base or cfg["local"]["api_base"]}
    model_cfg(local, a.model)  # fail fast on an unknown name
    jobs = []
    for ds, c, _ in split_sets(cfg, a.split, a.dataset and [a.dataset], a.seed):
        for mode in a.modes:
            cases = sorted((view_dir(c, mode) / "cases").iterdir())[: a.limit]
            out = c["paths"]["runs"] / f"{mode}-{a.model}"
            save_config(cfg, out)
            jobs += [(mode, case, out / f"r{r}" / case.name, a.model) for r in range(1, a.runs + 1) for case in cases]
    print(f"{len(jobs)} runs of {a.model} (finished ones are skipped)", flush=True)
    failed = 0
    for p in run_all(jobs, local, a.workers or local["workers"]):
        u = p["usage"]
        failed += p.get("failed", False)
        print(f"{p['mode']:6} {p['case_id']} {p['stop'][:30]:30} calls={p['tool_calls']:2} top={p['ranks'][:1]} "
              f"out_tok={u.get('output_tokens')} {u.get('wall_time_s')}s", flush=True)
    if failed:
        print(f"{failed} run(s) failed (failed.json, no prediction); run the same command again to retry them")


def cmd_serve_env(cfg, a):
    """Shell variables for cluster/run_local.sbatch, so serving settings come from the config."""
    from onset.agents.local import model_cfg

    local = cfg["local"]
    m, _ = model_cfg(local, a.model)
    print(f"VLLM_SPEC={local['vllm']} TORCH_BACKEND={local['torch_backend']} MODEL={m['hf']} "
          f"PARSER={m['tool_parser']} REASONING_PARSER={m.get('reasoning_parser', '')} MAX_LEN={local['max_model_len']} "
          f"SERVE_ARGS='{m.get('serve_args', '')}' LORA_NAME={m['name'] if m.get('lora') else ''} "
          f"LORA_PATH={m.get('lora', '')} LORA_RANK={cfg['sft']['train']['lora_r']}")


def cmd_local_check(cfg, a):
    from onset.agents.local import check

    ok, detail = check({**cfg["local"], "api_base": a.api_base or cfg["local"]["api_base"]}, a.model)
    print(("PASS" if ok else "FAIL") + ": " + detail)
    if not ok:
        raise SystemExit(1)


def cmd_score(cfg, a):
    from onset.eval.score import score_runs, summarize, summarize_ablation, write_store

    df, calls = score_runs(cfg)
    print(f"rebuilt {write_store(cfg, df, calls)}: {len(df)} runs, {len(calls)} calls")
    g, by_fault = summarize(df)
    print(g.round(3).to_string())
    print("\nservice AC@1 by fault (oracle -> oncall):")
    print(by_fault.round(2).to_string())
    ab = summarize_ablation(df)
    if len(ab):
        print("\nstep 3 ablation, service AC@1 on the shared cases (n per model and page type):")
        print(ab.round(2).to_string())


def cmd_compare(cfg, a):
    import tomllib

    import pandas as pd

    from onset.eval.compare import app_pick, case_means, load, paired, table

    c = cfg["compare"]
    pd.set_option("display.width", 200)
    if not a.plan:  # ad hoc: one mode, the models given; gaps are each model minus the first
        df = load(cfg, a.set, a.mode, a.models)
        print(table(cfg, df).round(3).to_string())
        cm = case_means(df)
        print(pd.DataFrame([paired(cm, a.models[0], m, k, c["n_boot"], c["seed"])
                            for m in a.models[1:] for k in ("ac1", "backed")]).round(3).to_string(index=False))
        return
    plan = tomllib.loads(open(a.plan).read())
    for e in plan["comparison"]:
        if "modes" in e:  # one model across two modes, paired per case: second mode − first
            x, y = (f"{e['model']}:{m}" for m in e["modes"])
            df = pd.concat([load(cfg, plan["set"], m, [e["model"]]).assign(model=f"{e['model']}:{m}") for m in e["modes"]])
            title = f"{e['model']}: {e['modes'][1]} - {e['modes'][0]}"
        else:
            df, x, y = load(cfg, plan["set"], e["mode"], [e["a"], e["b"]]), e["a"], e["b"]
            title = f"{e['mode']}: {y} - {x}"
        if e.get("dataset"):
            df, title = df[df.dataset == e["dataset"]], f"{title} ({e['dataset']})"
        print(f"\n== {title}{'  [PRIMARY]' if e.get('primary') else ''}")
        if missing := {x, y} - set(df.model):
            print(f"no runs for {', '.join(sorted(missing))}; skipped")
            continue
        t = table(cfg, df)
        print(t.round(3).to_string())
        cm = case_means(df)
        print(pd.DataFrame([paired(cm, x, y, k, c["n_boot"], c["seed"]) for k in ("ac1", "ac3", "backed")])
              .round(3).to_string(index=False))
        if e.get("primary"):
            ok = t.loc[y, "lo"] > t.loc[x, "hi"]
            print(f"phase 3 bar (CIs do not overlap): {'PASS' if ok else 'FAIL'} "
                  f"({y} {t.loc[y, 'lo']:.3f} vs {x} {t.loc[x, 'hi']:.3f})")
    ap_ = plan["app"]
    df = load(cfg, plan["set"], ap_["mode"], ap_["candidates"])
    top, ok, pick = app_pick(cfg, df, f"usd@{c['gpu_usd_per_hour'][0]}")
    print(f"\n== app model ({ap_['mode']}): top {top}; not clearly worse: {', '.join(ok)}; cheapest of those: {pick}")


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


def cmd_sft_data(cfg, a):
    from onset.train.sft import write_sft

    rows, out = write_sft(cfg)
    kept = [r for r in rows if r["drop"] is None]
    print(f"{len(kept)} of {len(rows)} teacher runs kept -> {out}")
    by = {}
    for r in rows:
        by.setdefault((r["model"], r["drop"] or "kept"), 0)
        by[(r["model"], r["drop"] or "kept")] += 1
    for (m, d), n in sorted(by.items()):
        print(f"  {m:6} {d:16} {n}")
    think = [r for r in rows if r["thinking_blocks"]]
    print(f"runs with thinking blocks: {len(think)} of {len(rows)}; "
          f"with readable thinking text: {sum(1 for r in think if r['thinking_chars'])}")


def cmd_grpo_table(cfg, a):
    from onset.eval.reward_table import write_table

    path, n = write_table(cfg)
    print(f"reward table: {n} train cases -> {path}")


def cmd_grpo_train(cfg, a):
    from onset.train.grpo import train

    train(cfg, a.out or cfg["paths"]["grpo"] / "run", a.max_steps)


def cmd_sft_train(cfg, a):
    from onset.train.lora import train

    train(cfg, a.out or cfg["paths"]["sft"] / "lora", a.max_steps)


def cmd_charts(cfg, a):
    from onset.eval.charts import write

    res = write(cfg, config.ROOT / "docs")
    for mode, models in res["modes"].items():
        for r in models.values():
            print(f"{mode:10} {r['name']:32} {r['service']:.0%} [{r['low']:.0%}, {r['high']:.0%}]  ${r['usd']:.4f}  n={r['cases']}, {r['runs']} runs")


def cmd_pack_cases(cfg, a):
    from onset.env.cases import manifest, pack

    listed = pack(cfg, Path(a.out))
    if not listed or manifest().keys() - listed.keys():   # e.g. the data drive is not plugged in
        raise SystemExit(f"packed {len(listed)} cases, but {len(manifest())} are published; configs/cases.json left as it was")
    (config.CONFIGS / "cases.json").write_text(json.dumps(listed, indent=1) + "\n")
    print(f"{len(listed)} dev on-call cases, {sum(x['bytes'] for x in listed.values()) / 1e6:.0f} MB -> {a.out}; "
          "fingerprints -> configs/cases.json")


def cmd_mcp(cfg, a):
    from onset.tools.mcp_app import serve

    serve(cfg)


def find_case(cfg, name):
    """An on-call case folder: a path, a made-up incident (fake-1) or a published dev case (downloaded once)."""
    from onset.env.cases import fetch, manifest
    from onset.env.fake import FAKE, build_fake, fake_cfg
    from onset.env.views import view_dir

    if (Path(name) / "task.json").exists():
        return Path(name).resolve()
    if name in FAKE:
        root = cfg["paths"]["app"] / "demo"   # kept: a resumed thread reads the same folder
        case = view_dir(fake_cfg(cfg, root), "oncall") / "cases" / name
        if not (case / "task.json").exists():
            shutil.rmtree(root, ignore_errors=True)
            build_fake(cfg, root)
        return case.resolve()
    if name in (listed := manifest()):
        try:
            return fetch(cfg, name, listed).resolve()
        except (OSError, ValueError) as e:
            raise SystemExit(f"could not download {name}: {e}")
    raise SystemExit(f"no such case: {name}. Give a case folder, fake-1 to fake-4, or an id from configs/cases.json")


def cmd_app(cfg, a):
    """One page through the on-call app graph; pauses for a human to approve the note (D-020)."""
    import time

    from langgraph.checkpoint.sqlite import SqliteSaver
    from langgraph.types import Command

    from onset import app, trace

    model, root = a.model or cfg["app"]["model"], cfg["paths"]["app"]
    cal_file = config.CONFIGS / f"calibration-{model}.json"
    calibration = json.loads(cal_file.read_text())["buckets"] if cal_file.exists() else {}
    if not calibration:
        print(f"no {cal_file.name}: confidence shows as unknown (run `onset app-calibrate`)")
    case = find_case(cfg, a.case)
    thread = a.thread or f"{case.name}-{time.strftime('%Y%m%d-%H%M%S')}"
    out = root / thread
    out.mkdir(parents=True, exist_ok=True)
    conf = {"configurable": {"thread_id": thread}}
    tracer = trace.Tracer(out, thread, model)
    with SqliteSaver.from_conn_string(str(root / "checkpoints.sqlite")) as saver:
        runner = app.make_runner(cfg, model, out, a.api_base, tracer)
        graph = app.build(runner, cfg["app"], cfg["evidence"], calibration, saver, tracer)
        state = graph.get_state(conf)
        started = state.values and (Path(state.values["case_dir"]).name, state.values.get("model", model))
        if started and started != (case.name, model):   # else the old case's note would be approved as this one's
            raise SystemExit(f"thread {thread} belongs to {started[0]} with {started[1]}, not {case.name} with {model}")
        if not state.next and state.values:   # finished: a new invoke would append its runs to the old vote
            print(f"thread {thread} already finished; its note is in {out}. Leave out --thread to start a new one.")
            return
        try:
            with tracer.span("onset app", "agent", {"case_id": case.name, "model": model}) as root_span:
                if not state.next:   # a new thread
                    graph.invoke({"case_dir": str(case), "model": model}, conf)
                elif state.next != ("review",):   # resume a thread that stopped mid-way; finished runs are reused
                    graph.invoke(None, conf)
                note = graph.get_state(conf).values["note"]
                (out / "note.draft.md").write_text(app.render(note))
                print(app.render(note))
                trace.output(root_span, app.render(note))
                try:
                    ok = a.yes or input("Approve and post this note? [y/N] ").strip().lower() == "y"
                except EOFError:   # no terminal: nobody said no, so the note keeps waiting
                    print(f"\nno terminal to ask in; the note waits. Approve it with --thread {thread} --yes")
                    return
                with tracer.span("review", input=app.render(note)) as s:
                    graph.invoke(Command(resume={"approved": ok}), conf)
                    trace.output(s, {"approved": ok, "asked": not a.yes})
                if ok:   # before the trace is sent: a Ctrl-C during the send must not lose an approved note
                    (out / "note.md").write_text(app.render(note))
                    (out / "note.json").write_text(json.dumps(note, indent=1))
        except app.RunFailed as e:
            raise SystemExit(f"the model did not answer: {e}\nNo note was written. Fix that, then resume with "
                             f"--case {a.case} --thread {thread}")
        finally:   # also after a crash or Ctrl-C: the spans so far say where it stopped
            print(trace.send(out, trace.target()))
    print(f"{'posted' if ok else 'not posted'}: {out}  (thread {thread})")


def cmd_trace_send(cfg, a):
    from onset import trace

    print(trace.send(cfg["paths"]["app"] / a.thread, trace.target()))


def cmd_app_calibrate(cfg, a):
    from onset.eval.calibrate import calibrate

    model = a.model or cfg["app"]["model"]
    buckets, n = calibrate(cfg, model)
    out = config.CONFIGS / f"calibration-{model}.json"
    out.write_text(json.dumps({"model": model, "set": "dev", "runs": cfg["app"]["runs"], "cases": n,
                               "buckets": buckets}, indent=1))
    for k, b in sorted(buckets.items()):
        print(f"{k:22} n={b['n']:3}  accuracy={b['correct'] / b['n']:.2f}")
    print(f"{n} dev cases -> {out}")


def cmd_gate(cfg, a):
    from onset.eval import gate

    folder = cfg["paths"]["replay"]
    if a.pack:
        print(f"packed {len(gate.write_pack(cfg, folder)['runs'])} runs into {folder / gate.RUNS}")
    problems = gate.run(cfg, folder, update=a.update or a.pack)
    for name, found in problems.items():
        print(f"{'FAIL' if found else 'PASS'} {name}" + (f": {len(found)} problem(s)" if found else ""))
        for p in found[:20]:
            print("  -", p)
    if problems["replay"]:
        print("Grades changed. If you meant to change scoring: `onset gate --update`, and re-score before comparing.")
    if problems["exam"]:
        print("What the model sees changed. Re-run the baselines (rule 5), then `onset gate --pack`.")
    if any(problems.values()):
        raise SystemExit(1)


def main(argv=None):
    from onset.env.views import MODES

    ap = argparse.ArgumentParser(prog="onset", description=__doc__)
    ap.add_argument("--config", help="settings file (default: configs/default.toml)")
    sub = ap.add_subparsers(dest="cmd", required=True)
    au = sub.add_parser("audit", help="leak audit: the blind export (raw), the built views, or both")
    au.add_argument("--target", choices=["raw", "views", "split", "all"], default="all")
    au.add_argument("--dataset", help="exported dataset to audit, e.g. re2-ss (default: [cases] dataset)")
    au.add_argument("--split", help="audit this split's views (views/<split>/) instead of the pilot views")
    au.add_argument("--modes", nargs="+", help="with --split: the modes that were built")
    au.add_argument("--seed", type=int, help="with --split: a view variant, views/<split>/s<seed>/ (default: [cases] seed)")
    v = sub.add_parser("views", help="build views: the pilot cases, or every case of a split (--split)")
    v.add_argument("--split", choices=["dev", "train", "test"])
    v.add_argument("--dataset", help="with --split: only this system")
    v.add_argument("--modes", nargs="+", choices=MODES, help="modes to build (default: all)")
    v.add_argument("--seed", type=int, help="with --split: a view variant, views/<split>/s<seed>/ (default: [cases] seed)")
    sub.add_parser("split", help="write the train/dev/test split once; afterwards check it is unchanged")
    r = sub.add_parser("run", help="run Claude models and BARO over the views")
    r.add_argument("--models", nargs="+")
    r.add_argument("--modes", nargs="+")
    r.add_argument("--workers", type=int)
    r.add_argument("--split", choices=["dev", "train", "test"], help="run on a split's views instead of the pilot views")
    r.add_argument("--dataset", help="with --split: only this system")
    r.add_argument("--seed", type=int, help="with --split: a view variant, views/<split>/s<seed>/ (default: [cases] seed)")
    r.add_argument("--runs", type=int, default=1, help="with --split: repeats per case")
    r.add_argument("--batch", type=lambda s: tuple(int(x) for x in s.split("/")), metavar="K/N",
                   help="with --split: only batch K of N (fixed per seed, systems mixed in proportion)")
    r.add_argument("--limit", type=int, help="first N cases per system and mode (smoke test)")
    r.add_argument("--cases", nargs="+", help="with --split: only these case ids (e.g. an SFT top-up)")
    q =sub.add_parser("run-local", help="run a [[local.models]] model on a split's views, runs/<split>/<ds>/<mode>-<model>/r<k>/")
    q.add_argument("--model", required=True, help="a [[local.models]] name; add -think for thinking on")
    q.add_argument("--split", default="dev", choices=["dev", "train", "test"])
    q.add_argument("--dataset", help="only this system")
    q.add_argument("--modes", nargs="+", default=["oncall"])
    q.add_argument("--runs", type=int, default=1, help="repeats per case")
    q.add_argument("--seed", type=int, help="a view variant, views/<split>/s<seed>/ (default: [cases] seed)")
    q.add_argument("--limit", type=int, help="first N cases per system and mode (smoke test)")
    q.add_argument("--workers", type=int)
    q.add_argument("--api-base", help="vLLM server address (default: [local] api_base)")
    for name, h in (("local-check", "one tool-call request to the vLLM server: PASS or FAIL"),
                    ("serve-env", "print the vLLM serving settings for a model, for cluster/run_local.sbatch")):
        sp = sub.add_parser(name, help=h)
        sp.add_argument("--model", required=True)
        if name == "local-check":
            sp.add_argument("--api-base", help="vLLM server address (default: [local] api_base)")
    pr = sub.add_parser("prior", help="no-telemetry prior: train-split root-cause frequencies, runs/<split>/<ds>/<mode>-prior/")
    pr.add_argument("--split", default="test", choices=["dev", "test"])
    pr.add_argument("--dataset", help="only this system")
    pr.add_argument("--modes", nargs="+", default=["oncall"])
    sub.add_parser("score", help="grade every run, rebuild the runs/onset.duckdb results store")
    cp = sub.add_parser("compare", help="paired case-bootstrap comparisons from the results store (run `score` first)")
    cp.add_argument("--plan", help="a comparison list, e.g. configs/compare_test.toml (overrides the flags below)")
    cp.add_argument("--set", default="test", help="the runs table's set: test, dev, train or pilot")
    cp.add_argument("--mode", default="oncall")
    cp.add_argument("--models", nargs="+", help="gaps are each model minus the first")
    sub.add_parser("shortcut", help="how much the alert delay gives away: BARO pivots and agent pivot moves")
    sub.add_parser("sft-data", help="teacher runs that are correct and supported -> SFT transcripts (run `score` first)")
    sub.add_parser("grpo-table", help="GRPO reward table for train cases -> runs/grpo/reward_table.json (laptop)")
    gt = sub.add_parser("grpo-train", help="GRPO from the SFT adapter, [grpo] settings (GPU node; resumes in --out)")
    gt.add_argument("--out", help="checkpoints and adapter folder (default: <paths.grpo>/run)")
    gt.add_argument("--max-steps", type=int, help="stop after N steps (smoke test)")
    st = sub.add_parser("sft-train", help="LoRA SFT of [sft.train] base on runs/sft/train.jsonl (GPU node; resumes in --out)")
    st.add_argument("--out", help="adapter and checkpoints folder (default: <paths.sft>/lora)")
    st.add_argument("--max-steps", type=int, help="stop after N optimizer steps, evaluating and saving there (smoke test)")
    ag = sub.add_parser("app", help="on-call app: one page (an on-call case folder) -> an incident note, after approval")
    ag.add_argument("--case", required=True, help="fake-1 to fake-4, a published case id such as re2-ob-0001, or an on-call case folder")
    ag.add_argument("--model", help="a [[local.models]] name or a [claude] alias (default: [app] model)")
    ag.add_argument("--api-base", help="vLLM server address (default: [local] api_base)")
    ag.add_argument("--thread", help="resume this thread id (default: a new one)")
    ag.add_argument("--yes", action="store_true", help="approve the note without asking")
    ts = sub.add_parser("trace-send", help="send an app thread's saved trace (address and keys in .env.tracing)")
    ts.add_argument("thread", help="a folder name under runs/app/")
    ac = sub.add_parser("app-calibrate", help="dev accuracy per (agreement, verified) bucket -> configs/calibration-<model>.json")
    ac.add_argument("--model", help="default: [app] model")
    ga = sub.add_parser("gate", help="CI gate: leak audit on fake incidents, re-grade saved runs, unchanged exam (exits 1)")
    ga.add_argument("--update", action="store_true", help="accept the current grades and exam as the expected ones")
    ga.add_argument("--pack", action="store_true", help="save the [gate] model's dev runs again, then --update (laptop)")
    sub.add_parser("charts", help="README charts and docs/results.json from the results store (run `score` first)")
    pc = sub.add_parser("pack-cases", help="zip the dev on-call cases for a GitHub release (laptop; audit them first)")
    pc.add_argument("--out", default="runs/case_zips")
    sub.add_parser("mcp", help="MCP server for Claude Code and Claude Desktop: open demo and dev cases from the chat (stdio)")
    a = ap.parse_args(argv)
    try:
        run_command(a)
    except (FileNotFoundError, ModuleNotFoundError) as e:   # no data, no GPU packages, or no claude command here
        raise SystemExit(f"{a.cmd}: {e}\n{NEEDS}")
    except Exception as e:
        import duckdb

        if isinstance(e, duckdb.IOException):   # no results store yet
            raise SystemExit(f"{a.cmd}: {e}\n{NEEDS}")
        raise


NEEDS = "Something this command needs is not on this machine. See 'Running it' in PROJECT.md."


def run_command(a):
    cfg = config.load(a.config)
    {"audit": cmd_audit, "views": cmd_views, "split": cmd_split, "run": cmd_run, "run-local": cmd_run_local,
     "local-check": cmd_local_check, "prior": cmd_prior, "serve-env": cmd_serve_env, "score": cmd_score,
     "compare": cmd_compare, "shortcut": cmd_shortcut, "sft-data": cmd_sft_data,
     "sft-train": cmd_sft_train, "grpo-table": cmd_grpo_table, "grpo-train": cmd_grpo_train,
     "app": cmd_app, "app-calibrate": cmd_app_calibrate, "gate": cmd_gate, "mcp": cmd_mcp, "pack-cases": cmd_pack_cases, "charts": cmd_charts, "trace-send": cmd_trace_send}[a.cmd](cfg, a)


if __name__ == "__main__":
    main()
