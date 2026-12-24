"""How an answer is graded."""

from onset.eval.score import score_one, service_of

SERVICES = ["checkoutservice", "redis", "redis-cart", "frontend"]
ANS = {"service": "redis-cart", "indicator": "cpu", "fault": "cpu"}


def test_longest_service_name_wins():
    assert service_of("redis-cart_cpu", SERVICES) == "redis-cart"
    assert service_of(" Redis_cpu ", SERVICES) == "redis"


def test_a_service_listed_twice_counts_once():
    ranks = ["checkoutservice_mem", "checkoutservice_cpu", "frontend_cpu", "redis-cart_mem"]
    s = score_one({"ranks": ranks}, ANS, SERVICES)
    assert s["svc@3"] == 1 and s["svc@1"] == 0  # 4th entry, 3rd distinct service


def test_db_first_answer():
    # Sock Shop's *-db metrics are on no candidate list. Skipping one would move the second answer up to first place.
    services = ["carts", "payment", "session"]
    s = score_one({"ranks": ["session-db_diskio", "payment_latency"]}, {"service": "payment", "indicator": "latency"}, services)
    assert (s["svc@1"], s["svc@3"]) == (0, 1)
    assert score_one({"ranks": ["carts-db_cpu"]}, {"service": "carts", "indicator": "cpu"}, services)["svc@1"] == 1   # RCAEval's rule
    unknown = score_one({"ranks": ["user-db_cpu", "x_cpu", "y_cpu", "payment_cpu"]}, {"service": "payment", "indicator": "cpu"}, services)
    assert unknown["svc@3"] == 0


def test_right_service_wrong_kind_is_svc_but_not_ind():
    s = score_one({"ranks": ["REDIS-CART_mem "]}, ANS, SERVICES)
    assert (s["svc@1"], s["ind@1"]) == (1, 0)
