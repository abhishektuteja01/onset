"""Pages for the on-call view: a Prometheus-style user-facing rule, else a detector page."""

import pandas as pd


def rule_alert(series, t0, inject, label, phase, a):
    """First firing of a mean + k*sd rule after the fault; None if it never fires.

    series: one signal indexed by Unix seconds. t0: file start. phase: offset of the
    evaluation grid, so the grid never lines up with the fault. a: the [alert] settings.
    """
    s = series.dropna()
    base = s[(s.index >= t0) & (s.index < t0 + a["baseline_s"])]
    if len(base) < a["min_baseline_points"]:
        return None
    mu = base.mean()
    sd = max(base.std(), a["min_sd_frac"] * abs(mu), 1e-6)
    step = a["eval_every_s"]
    streak = 0
    for t in range(int(t0 + a["baseline_s"] + step + phase), int(s.index.max()) + 1, step):
        recent = s[(s.index >= t - step) & (s.index < t)]
        streak = streak + 1 if len(recent) and recent.mean() > mu + a["threshold_sd"] * sd else 0
        # a firing before the fault is a false alarm; for now it is skipped (PROJECT.md open question 5)
        if streak >= a["for_evals"] and t >= inject:
            ratio = recent.mean() / mu if mu else float("inf")
            return t + a["group_wait_s"], f"[FIRING] {label} {ratio:.1f}x baseline for 1m"
    return None


def alert_for(case_dir, inject, rng, cfg):
    """(alert_time, alert_text, source, file_end) for one case. source: slo_rule or fallback_detector."""
    a, d = cfg["alert"], cfg["detector"]
    cols = [s["column"] for s in a["signals"]]
    m = pd.read_csv(case_dir / "metrics.csv", usecols=lambda c: c == "time" or c in cols)
    m = m.set_index("time").sort_index()
    t0 = m.index.min()
    phase = int(rng.uniform(0, a["eval_every_s"]))
    fired = [rule_alert(m[s["column"]].ffill(), t0, inject, s["label"], phase, a)
             for s in a["signals"] if s["column"] in m]
    fired = [f for f in fired if f]
    if fired:
        t, text = min(fired)
        return int(t), text, "slo_rule", int(m.index.max())
    # no user-facing symptom: a detector pages without naming a service
    t = inject + int(rng.uniform(*d["delay_s"]))
    return t, d["text"], "fallback_detector", int(m.index.max())
