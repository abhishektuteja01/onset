"""The Prometheus-style rule: when it fires, and when it must not."""

import numpy as np
import pandas as pd

from onset import config
from onset.env.alerts import rule_alert

A = config.load()["alert"]  # baseline 300 s, checks every 60 s, 2 in a row, +30 s, mean + 3 sd


def series(n=1500, high=()):
    """Baseline around 100 (sd floor 5, so the threshold is 115); 200 inside each (start, end) span."""
    v = np.where(np.arange(n) % 2 == 0, 99.0, 101.0)
    for s, e in high:
        v[s:e] = 200.0
    return pd.Series(v, index=np.arange(n, dtype=float))


def fire(s, inject):
    return rule_alert(s, 0, inject, "frontend p90 latency", 0, A)


def test_sustained_breach_fires_after_two_checks_plus_group_wait():
    t, text = fire(series(high=[(600, 1500)]), inject=600)
    assert t == 720 + A["group_wait_s"]  # checks at 660 and 720 both breach
    assert text.startswith("[FIRING] frontend p90 latency 2.0x")


def test_single_breached_check_does_not_fire():
    assert fire(series(high=[(600, 660)]), inject=500) is None


def test_false_alarm_before_fault_is_skipped():
    # breaches at 420-540 fire before the fault; the rule resets and fires on the real fault
    t, _ = fire(series(high=[(400, 520), (900, 1500)]), inject=900)
    assert t == 1020 + A["group_wait_s"]
