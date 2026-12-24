"""Paired comparisons over the results store: per-model AC@1 with case-bootstrap CIs, paired gaps, cost per run.

Runs of a case are averaged first, then cases are resampled: repeats are not independent evidence.
"""

import duckdb
import numpy as np
import pandas as pd

METRICS = {"ac1": "svc@1", "ac3": "svc@3", "ind1": "ind@1", "backed": "correct_backed"}


def load(cfg, set_name, mode, models):
    path = cfg["paths"]["runs"] / "onset.duckdb"
    with duckdb.connect(str(path), read_only=True) as db:
        df = db.execute('SELECT * FROM runs WHERE "set" = ? AND mode = ? AND list_contains(?, model)',
                        [set_name, mode, list(models)]).df()
    # a run that never submitted is in the store with svc@1 = 0 and stays in: it counts as wrong
    return df.assign(correct_backed=((df["svc@1"] == 1) & (df["supported"] == True)).astype(float))  # noqa: E712


def case_means(df):
    """One row per (model, case): each metric averaged over that case's runs."""
    return df.groupby(["model", "dataset", "case"])[[*METRICS.values(), "calls", "wall_s", "cost"]].mean().reset_index()


def boot_ci(x, n_boot, seed, alpha=0.05):
    """Percentile CI of the mean of per-case values x, resampling cases."""
    x = np.asarray(x, float)
    idx = np.random.default_rng(seed).integers(0, len(x), (n_boot, len(x)))
    lo, hi = np.quantile(x[idx].mean(1), [alpha / 2, 1 - alpha / 2])
    return x.mean(), lo, hi


def paired(cm, a, b, metric, n_boot, seed):
    """b − a on the cases both have; a case missing from either side is dropped from both."""
    w = cm[cm.model.isin([a, b])].pivot(index="case", columns="model", values=METRICS[metric]).dropna()
    d = w[b] - w[a]
    mean, lo, hi = boot_ci(d, n_boot, seed)
    return {"a": a, "b": b, "metric": metric, "n": len(d), "gap": mean, "lo": lo, "hi": hi,
            "better": int((d > 0).sum()), "worse": int((d < 0).sum())}


def run_cost(cfg, model, runs):
    """$ per run: Claude's logged API-equivalent cost; a local model's GPU-seconds at each [compare] price."""
    local = {m["name"] for m in cfg["local"]["models"]}
    if model.split(":")[0].removesuffix("-think") not in local:  # "<model>:<mode>" in a two-mode comparison
        return {"usd": runs["cost"].mean()}
    gpu_s = runs["wall_s"].mean() / cfg["local"]["workers"]  # [local] workers requests share one GPU
    return {"gpu_s": gpu_s, **{f"usd@{p}": gpu_s / 3600 * p for p in cfg["compare"]["gpu_usd_per_hour"]}}


def table(cfg, df):
    """Per model: n, runs, AC@1 [CI], AC@3, ind@1, correct-and-backed, calls, cost, AC@1 per system."""
    c = cfg["compare"]
    cm, rows = case_means(df), []
    for model, g in cm.groupby("model", sort=False):
        runs = df[df.model == model]
        m, lo, hi = boot_ci(g["svc@1"], c["n_boot"], c["seed"])
        rows.append({"model": model, "n": len(g), "runs": len(runs), "ac1": m, "lo": lo, "hi": hi,
                     "ac3": g["svc@3"].mean(), "ind1": g["ind@1"].mean(), "backed": g["correct_backed"].mean(),
                     "calls_med": runs["calls"].median(), **run_cost(cfg, model, runs),
                     **{f"ac1_{ds}": x["svc@1"].mean() for ds, x in g.groupby("dataset")}})
    return pd.DataFrame(rows).set_index("model")


def app_pick(cfg, df, cost_col):
    """The cheapest model whose paired AC@1 gap to the top model has a CI that includes 0."""
    c, t, cm = cfg["compare"], table(cfg, df), case_means(df)
    top = t["ac1"].idxmax()
    ok = [m for m in t.index if m == top or paired(cm, top, m, "ac1", c["n_boot"], c["seed"])["hi"] >= 0]
    costs = [t[c] for c in (cost_col, "usd") if c in t]   # no GPU column when only Claude ran, no usd when only local models did
    cost = costs[0].fillna(costs[-1])
    return top, ok, cost[ok].idxmin()
