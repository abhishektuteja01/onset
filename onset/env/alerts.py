"""Pages for the on-call view: a Prometheus-style user-facing rule, else a detector that names no service.

Both return (fire_time or None, text or None, early), where early counts firings before the fault.
Early firings are skipped for now (DECISIONS.md D-005) but counted, to decide later whether to show them.
"""

import numpy as np
import pandas as pd


def _baseline(df, t0, a):
    """Mean and floored sd per column over the first baseline_s; columns with too few points are dropped."""
    base = df[(df.index >= t0) & (df.index < t0 + a["baseline_s"])]
    base = base.loc[:, base.count() >= a["min_baseline_points"]]
    mu = base.mean()
    sd = np.maximum(np.maximum(base.std(), a["min_sd_frac"] * mu.abs()), 1e-6)
    return mu, sd


def _first_firing(df, t0, inject, phase, a, hot):
    """Walk the evaluation grid; hot(recent_means, mu, sd) says whether one check breaches.

    Fires after for_evals hot checks in a row. A firing before the fault is counted and skipped;
    the streak resets so the next firing must build up again.
    """
    mu, sd = _baseline(df, t0, a)
    if mu.empty:
        return None, 0
    df = df[mu.index]
    step, streak, early = a["eval_every_s"], 0, 0
    for t in range(int(t0 + a["baseline_s"] + step + phase), int(df.index.max()) + 1, step):
        recent = df[(df.index >= t - step) & (df.index < t)].mean()
        streak = streak + 1 if hot(recent, mu, sd) else 0
        if streak >= a["for_evals"]:
            if t >= inject:
                return t, early
            early, streak = early + 1, 0
    return None, early


def rule_alert(series, t0, inject, label, phase, a):
    """User-facing rule: the last minute's mean > baseline mean + k*sd, held for for_evals checks.

    series: one signal indexed by Unix seconds. t0: file start. phase: offset of the
    evaluation grid, so the grid never lines up with the fault. a: the [alert] settings.
    """
    df = series.dropna().to_frame()
    t, early = _first_firing(df, t0, inject, phase, a,
                             lambda r, mu, sd: bool((r > mu + a["threshold_sd"] * sd).all()))
    if t is None:
        return None, None, early
    recent = df[(df.index >= t - a["eval_every_s"]) & (df.index < t)].iloc[:, 0].mean()
    mu = _baseline(df, t0, a)[0].iloc[0]
    ratio = recent / mu if mu else float("inf")
    return t + a["group_wait_s"], f"[FIRING] {label} {ratio:.1f}x baseline for 1m", early


def detector_alert(metrics, t0, inject, phase, a, d):
    """System-wide detector: fires when at least min_services services each have a metric past k*sd.

    A column's service is the part of its name before the first "_" (cartservice_cpu -> cartservice).
    Counting services, not columns, stops one sick service's cpu+mem+socket from paging alone.
    """
    services = pd.Series(metrics.columns.str.split("_", n=1).str[0], index=metrics.columns)

    def hot(recent, mu, sd):
        z = (recent - mu) / sd
        breach = (z.abs() if d["two_sided"] else z) > d["threshold_sd"]
        return services[breach[breach].index].nunique() >= d["min_services"]

    t, early = _first_firing(metrics, t0, inject, phase, a, hot)
    return (t + a["group_wait_s"], d["text"], early) if t is not None else (None, None, early)


def entry_service(cfg):
    """The system's user-facing entry service; a KeyError means the system is missing from [systems]."""
    return cfg["systems"][cfg["cases"]["dataset"]]


def alert_for(case_dir, inject, rng, cfg):
    """One case's page as a dict: alert_time (None if nothing fired), alert_text, source, file_end,
    early_rule and early_detector. source: slo_rule, detector or no_page.
    The detector runs on every case, so its early firings are known even where the rule paged.
    """
    a, d = cfg["alert"], cfg["detector"]
    m = pd.read_csv(case_dir / "metrics.csv").set_index("time").sort_index()
    m = m.replace([np.inf, -np.inf], np.nan).ffill()
    t0 = m.index.min()
    phase = int(rng.uniform(0, a["eval_every_s"]))
    entry = entry_service(cfg)
    signals = {f"{entry}_{s['metric']}": (f"{entry} {s['label']}", s["required"]) for s in a["signals"]}
    missing = [c for c, (_, req) in signals.items() if req and c not in m]
    if missing:  # skipping would silently turn every page into a detector page
        raise KeyError(f"{case_dir.name}: no alert column {missing}; check [systems] in the config")
    rules = [rule_alert(m[col], t0, inject, label, phase, a) for col, (label, _) in signals.items() if col in m]
    det = detector_alert(m, t0, inject, phase, a, d)
    out = {"file_end": int(m.index.max()), "early_rule": sum(r[2] for r in rules), "early_detector": det[2]}
    fired = [r[:2] for r in rules if r[0] is not None]
    if fired:
        t, text = min(fired)
        return {**out, "alert_time": int(t), "alert_text": text, "source": "slo_rule"}
    if det[0] is not None:  # no user-facing symptom: the detector pages without naming a service
        return {**out, "alert_time": int(det[0]), "alert_text": det[1], "source": "detector"}
    return {**out, "alert_time": None, "alert_text": None, "source": "no_page"}
