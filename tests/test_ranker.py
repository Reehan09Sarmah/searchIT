import numpy as np
import pandas as pd

from searchit.ranker import (
    GRID,
    LABEL_GAIN,
    fit,
    group_sizes,
    inner_split,
    ndcg_by_query,
    ranked_ids,
    select_params,
    training_rows,
    validation_score,
)

PARAMS = {"learning_rate": 0.3, "num_leaves": 7, "min_child_samples": 5}


def synthetic(n_queries=30, per_query=20, seed=0):
    rng = np.random.default_rng(seed)
    rows = []
    for q in range(n_queries):
        signal = rng.random(per_query)
        for i in range(per_query):
            label = 2 if signal[i] > 0.8 else 1 if signal[i] > 0.5 else 0
            rows.append({"query_id": q, "product_id": q * 1000 + i, "label": label,
                         "judged": bool(i % 4), "signal": signal[i], "noise": rng.random()})
    return pd.DataFrame(rows)


def test_label_gain_is_linear_like_the_metric():
    assert LABEL_GAIN == [0, 1, 2]


def test_grid_has_twelve_combinations():
    assert len(GRID) == 12


def test_inner_split_is_by_query_and_disjoint():
    fit_ids, valid_ids = inner_split(range(100), seed=3)
    assert not set(fit_ids) & set(valid_ids)
    assert len(valid_ids) == 20 and len(fit_ids) == 80
    assert inner_split(range(100), seed=3) == (fit_ids, valid_ids)


def test_variant_b_keeps_only_judged_rows():
    frame = synthetic()
    assert training_rows(frame, "A") is frame
    assert training_rows(frame, "B")["judged"].all()


def test_group_sizes_follow_query_order():
    assert list(group_sizes(synthetic(3, 5))) == [5, 5, 5]


def test_ranker_learns_to_sort_by_the_informative_feature():
    frame = synthetic()
    train, valid = frame[frame["query_id"] < 24], frame[frame["query_id"] >= 24]
    model = fit(train, valid, ["signal", "noise"], PARAMS, "A", n_estimators=60)
    assert validation_score(model) > 0.9
    one = valid[valid["query_id"] == 24]
    top = ranked_ids(one, model.predict(one[["signal", "noise"]]))
    labels = one.set_index("product_id")["label"]
    assert labels[top[0]] == labels.max()


def test_select_params_returns_the_best_validation_score():
    frame = synthetic()
    train, valid = frame[frame["query_id"] < 24], frame[frame["query_id"] >= 24]
    score, params = select_params(train, valid, ["signal", "noise"], "A", grid=[PARAMS, {**PARAMS, "num_leaves": 3}], n_estimators=30)
    assert params in (PARAMS, {**PARAMS, "num_leaves": 3}) and score > 0.8


def test_ndcg_by_query_reads_the_scores_not_the_row_order():
    frame = synthetic(2, 5)
    gains = {q: {int(p): int(g) for p, g in zip(rows["product_id"], rows["label"], strict=True)}
             for q, rows in frame.groupby("query_id")}
    perfect = ndcg_by_query(frame, frame["label"].to_numpy(), gains)
    worst = ndcg_by_query(frame, -frame["label"].to_numpy(), gains)
    assert all(v is None or v == 1.0 for v in perfect.values())
    assert all(worst[q] is None or worst[q] < 1.0 for q in worst)
