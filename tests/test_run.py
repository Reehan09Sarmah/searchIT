from pytest import approx

from searchit.eval.run import evaluate
from searchit.eval.split import query_folds

GAINS = {q: {10 * q + 1: 2, 10 * q + 2: 1, 10 * q + 3: 0} for q in range(10)}
QUERIES = {q: str(q) for q in range(10)}
FOLDS = query_folds(list(range(10)))


def oracle(text):
    gains = GAINS[int(text)]
    return sorted(gains, key=gains.get, reverse=True)


def test_oracle_scores_one():
    result = evaluate(oracle, QUERIES, GAINS, FOLDS)
    assert result["ndcg"]["mean"] == approx(1.0)
    assert result["capped_recall"]["mean"] == approx(1.0)
    assert len(result["ndcg"]["folds"]) == 5


def test_empty_ranking_scores_zero():
    result = evaluate(lambda text: [], QUERIES, GAINS, FOLDS)
    assert result["ndcg"]["mean"] == 0.0
    assert result["recall"]["mean"] == 0.0


def test_query_without_relevant_products_is_skipped():
    gains = {**GAINS, 5: {51: 0, 52: 0}}
    result = evaluate(oracle_with(gains), QUERIES, gains, FOLDS)
    assert result["ndcg"]["mean"] == approx(1.0)


def oracle_with(gains):
    return lambda text: sorted(gains[int(text)], key=gains[int(text)].get, reverse=True)


def test_per_query_scores_returns_each_query():
    from searchit.eval.run import per_query_scores

    scores = per_query_scores(oracle, QUERIES, GAINS, [0, 1], 500, 10)
    assert set(scores["ndcg"]) == {0, 1}
    assert scores["ndcg"][0] == approx(1.0)


def test_recall_curve_oracle_and_monotone():
    from searchit.eval.run import recall_curve

    curve = recall_curve(oracle, QUERIES, GAINS, FOLDS, [1, 2, 5])
    means = [curve[k]["mean"] for k in (1, 2, 5)]
    assert means == sorted(means)
    assert curve[5]["mean"] == approx(1.0)
    assert curve[1]["mean"] == approx(0.5)
    assert len(curve[1]["folds"]) == 5


def test_recall_curve_exact_only_skips_queries_without_exact():
    from searchit.eval.run import recall_curve

    gains = {**GAINS, 5: {51: 1, 52: 0}}
    curve = recall_curve(oracle_with(gains), QUERIES, gains, FOLDS, [1], min_gain=2)
    assert curve[1]["mean"] == approx(1.0)


def test_recall_curve_empty_ranking_is_zero():
    from searchit.eval.run import recall_curve

    assert recall_curve(lambda text: [], QUERIES, GAINS, FOLDS, [3])[3]["mean"] == 0.0


def test_oracle_ndcg_curve_grows_with_shortlist():
    from searchit.eval.run import oracle_ndcg_curve

    gains = {0: {**{100 + i: 0 for i in range(12)}, 200: 2, 201: 2}}
    ranking = [100 + i for i in range(12)] + [200, 201]
    curve = oracle_ndcg_curve(lambda text: ranking, {0: "x"}, gains, [([], [0])], [10, 20])
    assert curve[10]["mean"] == 0.0
    assert curve[20]["mean"] == approx(1.0)


def test_oracle_ndcg_ignores_order_within_shortlist():
    from searchit.eval.run import oracle_ndcg_curve

    gains = {0: {1: 2, 2: 1, 3: 0}}
    for ranking in ([3, 2, 1], [1, 2, 3]):
        curve = oracle_ndcg_curve(lambda text, r=ranking: r, {0: "x"}, gains, [([], [0])], [3])
        assert curve[3]["mean"] == approx(1.0)
