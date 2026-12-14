from searchit.eval.tune import best_config

TABLE = {
    "x": {"ndcg": {1: 0.2, 2: 0.2, 3: 0.9}},
    "y": {"ndcg": {1: 0.8, 2: 0.6, 3: 0.1}},
}


def test_picks_config_with_best_mean_on_given_queries():
    assert best_config(TABLE, [1, 2], "ndcg") == "y"
    assert best_config(TABLE, [3], "ndcg") == "x"


def test_skips_none_and_breaks_ties_by_order():
    table = {"x": {"ndcg": {1: None, 2: 0.5}}, "y": {"ndcg": {1: 0.9, 2: 0.5}}}
    assert best_config(table, [2], "ndcg") == "x"
    assert best_config(table, [1, 2], "ndcg") == "y"
