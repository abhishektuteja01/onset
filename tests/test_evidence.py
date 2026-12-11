"""Evidence check v1 (D-013): what counts as looking at the root, and what counts as a change."""

from onset import config
from onset.eval.evidence import check, load_records

EV = config.load()["evidence"]
SERVICES = ["checkoutservice", "redis", "redis-cart", "frontend"]
FLAT = [1.0] * 20
STEP = [1.0] * 10 + [5.0] * 10


def run(*calls):
    """[(call, result)] from (tool, args, result) triples, numbered in order."""
    return [({"seq": i, "tool": t, "args": a, "ok": True}, r) for i, (t, a, r) in enumerate(calls, 1)]


def metric(name, values):
    return ("get_metric", {"name": name}, {"name": name, "series": [[i, v] for i, v in enumerate(values)]})


def test_ranking_alone_is_not_a_look():
    ranked = {"modality": "metrics", "ranked": [{"name": "checkoutservice_cpu", "score": 99.0}]}
    assert check(run(("rank_anomalies", {}, ranked)), "checkoutservice", SERVICES, EV) == \
        {"looked": False, "supported": False}


def test_look_without_change_is_unsupported():
    assert check(run(metric("checkoutservice_cpu", FLAT)), "checkoutservice", SERVICES, EV) == \
        {"looked": True, "supported": False}


def test_similar_service_name_is_not_the_root():
    assert check(run(metric("redis-cart_cpu", STEP)), "redis", SERVICES, EV) == {"looked": False, "supported": False}


def test_unfiltered_trace_rows_count():
    """Root rows inside an unfiltered summary count, and a 1.8x drop counts the same as a 1.8x rise (a percent rule would miss the drop: -44%)."""
    def summary(before, after):
        rows = [{"service": "frontend", "before": {"requests": 100, "p90_ms": 50}, "after": {"requests": 100, "p90_ms": 50}},
                {"service": "checkoutservice", "before": {"requests": 100, "p90_ms": before},
                 "after": {"requests": 100, "p90_ms": after}}]
        return ("trace_summary", {}, {"rows": rows})
    for before, after in ((10, 18), (18, 10)):
        assert check(run(summary(before, after)), "checkoutservice", SERVICES, EV)["supported"]


def test_step_before_the_pivot_still_counts():
    """A spike that ends before the pivot leaves before/after means level, but the run saw it in the series."""
    name, spike = "checkoutservice_cpu", [0.4] * 20 + [18.0] * 6 + [0.4] * 4
    call = ("get_metric", {"name": name}, {"name": name, "series": [[i, v] for i, v in enumerate(spike)],
                                           "before_inject": {"mean": 3.4}, "after_inject": {"mean": 3.4}})
    assert check(run(call), "checkoutservice", SERVICES, EV)["supported"]


def test_log_groups_are_not_evidence():
    groups = {"matches": 4, "groups": [{"service": "checkoutservice", "pattern": "x", "before": 0, "after": 4}]}
    assert check(run(("search_logs", {"service": "checkoutservice"}, groups)), "checkoutservice", SERVICES, EV) == \
        {"looked": False, "supported": False}


def test_missing_record_is_unknown_not_unsupported(tmp_path):
    (tmp_path / "calls.jsonl").write_text("")  # a pilot run kept calls but no results
    assert check(load_records(tmp_path), "checkoutservice", SERVICES, EV) == {"looked": None, "supported": None}
