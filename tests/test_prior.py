"""The no-telemetry prior counts train answers only (rule 3)."""

from onset.eval.prior import prior_ranks


def test_prior_uses_train_only():
    answers = {"tr1": {"service": "a", "indicator": "cpu"},
               **{f"te{i}": {"service": "b", "indicator": "mem"} for i in range(5)}}  # test answers outnumber train
    ranks = prior_ranks(answers, ["tr1"], ["a", "b", "c"], seed=0)
    assert ranks[0] == "a_cpu"
    assert "b_mem" not in ranks
