from pytest import approx

from searchit.eval.compare import paired_comparison


def test_counts_and_mean_difference():
    a = {1: 0.5, 2: 0.5, 3: 0.5, 4: 0.5}
    b = {1: 0.7, 2: 0.5, 3: 0.4, 4: 0.9}
    r = paired_comparison(a, b)
    assert r["n"] == 4
    assert r["mean_diff"] == approx((0.2 + 0.0 - 0.1 + 0.4) / 4)
    assert (r["improved"], r["same"], r["worse"]) == (0.5, 0.25, 0.25)


def test_none_in_either_variant_is_skipped():
    r = paired_comparison({1: 0.5, 2: None, 3: 0.2}, {1: 0.6, 2: 0.9, 3: None})
    assert r["n"] == 1
    assert r["mean_diff"] == approx(0.1)


def test_identical_variants_have_zero_interval():
    scores = {q: q / 10 for q in range(10)}
    r = paired_comparison(scores, scores)
    assert (r["mean_diff"], r["ci_low"], r["ci_high"]) == (0.0, 0.0, 0.0)
    assert r["same"] == 1.0


def test_interval_brackets_mean_and_is_reproducible():
    a = {q: 0.5 for q in range(50)}
    b = {q: 0.5 + (0.1 if q % 3 else -0.05) for q in range(50)}
    r = paired_comparison(a, b)
    assert r["ci_low"] <= r["mean_diff"] <= r["ci_high"]
    assert r["ci_low"] > 0
    assert paired_comparison(a, b) == r


def test_constant_gain_gives_tight_positive_interval():
    r = paired_comparison({q: 0.2 for q in range(30)}, {q: 0.3 for q in range(30)})
    assert r["ci_low"] == approx(0.1) and r["ci_high"] == approx(0.1)
    assert r["improved"] == 1.0


def test_overlap_counts():
    from searchit.eval.compare import overlap_counts

    result = overlap_counts([1, 2, 3, 4], [3, 4, 5, 6], {1, 3, 5, 9}, k=3)
    assert result == {"a_only": 1, "both": 1, "b_only": 1, "neither": 1}


def test_overlap_respects_k():
    from searchit.eval.compare import overlap_counts

    result = overlap_counts([1, 2, 3], [3, 2, 1], {3}, k=1)
    assert result == {"a_only": 0, "both": 0, "b_only": 1, "neither": 0}
