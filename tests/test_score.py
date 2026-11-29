"""Scorer edge cases."""

import json

from onset.eval.score import score_one, score_runs, service_of

SERVICES = ["checkoutservice", "redis", "redis-cart", "frontend"]
ANS = {"service": "redis-cart", "indicator": "cpu", "fault": "cpu"}


def test_longest_service_name_wins():
    assert service_of("redis-cart_cpu", SERVICES) == "redis-cart"
    assert service_of(" Redis_cpu ", SERVICES) == "redis"
    assert service_of("unknown_cpu", SERVICES) is None


def test_empty_submission_scores_zero():
    assert score_one({"ranks": []}, ANS, SERVICES) == {"svc@1": 0, "svc@3": 0, "ind@1": 0, "submitted": 0}


def test_a_service_listed_twice_counts_once():
    ranks = ["checkoutservice_mem", "checkoutservice_cpu", "frontend_cpu", "redis-cart_mem"]
    s = score_one({"ranks": ranks}, ANS, SERVICES)
    assert s["svc@3"] == 1 and s["svc@1"] == 0  # 4th entry, 3rd distinct service


def test_right_service_wrong_kind_is_svc_but_not_ind():
    s = score_one({"ranks": ["REDIS-CART_mem "]}, ANS, SERVICES)
    assert (s["svc@1"], s["ind@1"]) == (1, 0)
    assert score_one({"ranks": [" Redis-Cart_CPU"]}, ANS, SERVICES)["ind@1"] == 1


def test_stray_files_in_runs_are_skipped(tmp_path):
    (tmp_path / "agent_tasks").mkdir()
    (tmp_path / "agent_tasks" / "ds.answers.jsonl").write_text(json.dumps({"case_id": "c1", **ANS}) + "\n")
    case = tmp_path / "views" / "oncall-ds" / "cases" / "c1"
    case.mkdir(parents=True)
    (case / "task.json").write_text(json.dumps({"candidate_services": SERVICES}))
    run = tmp_path / "runs" / "oncall-m" / "c1"
    run.mkdir(parents=True)
    (run / "prediction.json").write_text(json.dumps({"case_id": "c1", "ranks": ["redis-cart_cpu"]}))
    (tmp_path / "runs" / "scores.csv").write_text("old")
    (tmp_path / "runs" / "oncall-m" / "config.toml").write_text("")
    cfg = {"paths": {k: tmp_path / k for k in ("agent_tasks", "views", "runs")}, "cases": {"dataset": "ds"}}
    df = score_runs(cfg)
    assert len(df) == 1 and df["ind@1"].iloc[0] == 1
