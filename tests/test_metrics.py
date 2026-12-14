from pytest import approx

from searchit.eval.metrics import (
    mean_skipping_none,
    ndcg_at_k,
    recall_at_k,
    recall_capped_at_k,
    relevant_ids,
)

A, B, C, D = 1, 2, 3, 4
GAINS = {A: 2, B: 1, C: 0, D: 1}


def test_recall_at_k():
    assert recall_at_k([C, A, B], relevant_ids(GAINS), 3) == approx(2 / 3)
    assert recall_at_k([C, A, B], relevant_ids(GAINS, min_gain=2), 3) == 1.0


def test_recall_capped():
    relevant = relevant_ids(GAINS)
    assert recall_at_k([A, B], relevant, 2) == approx(2 / 3)
    assert recall_capped_at_k([A, B], relevant, 2) == 1.0
    assert recall_capped_at_k([C, A, B], relevant, 3) == approx(2 / 3)


def test_ndcg_at_k():
    assert ndcg_at_k([C, A, B], GAINS, 3) == approx(0.5627, abs=1e-3)
    assert ndcg_at_k([A, B, C], GAINS, 3) == approx(0.8403, abs=1e-3)
    assert ndcg_at_k([A, B, D], GAINS, 3) == approx(1.0)


def test_unjudged_counts_as_zero():
    assert ndcg_at_k([99, A, B], GAINS, 3) == approx(ndcg_at_k([C, A, B], GAINS, 3))


def test_short_list():
    assert ndcg_at_k([A], GAINS, 10) is not None
    assert recall_at_k([A], relevant_ids(GAINS), 10) == approx(1 / 3)


def test_no_relevant_is_none():
    assert recall_at_k([A], set(), 3) is None
    assert recall_capped_at_k([A], set(), 3) is None
    assert ndcg_at_k([A], {A: 0, B: 0}, 3) is None


def test_mean_skipping_none():
    assert mean_skipping_none([1.0, None, 0.5]) == 0.75
    assert mean_skipping_none([None, None]) is None
