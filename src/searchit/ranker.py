from itertools import product

import lightgbm as lgb
import numpy as np

from searchit.eval.metrics import ndcg_at_k

LABEL_GAIN = [0, 1, 2]
VARIANTS = ("A", "B")
FIXED = {
    "objective": "lambdarank", "metric": "ndcg", "label_gain": LABEL_GAIN,
    "n_estimators": 500, "random_state": 0, "deterministic": True, "force_row_wise": True,
    "importance_type": "gain", "verbose": -1,
}
GRID = [
    {"learning_rate": rate, "num_leaves": leaves, "min_child_samples": rows}
    for rate, leaves, rows in product((0.03, 0.1), (7, 15, 31), (20, 100))
]
STOP_AFTER = 50
VALIDATION_SHARE = 0.2


def group_sizes(frame):
    return frame.groupby("query_id", sort=False).size().to_numpy()


def inner_split(query_ids, seed, share=VALIDATION_SHARE):
    shuffled = np.random.default_rng(seed).permutation(sorted(query_ids))
    cut = int(len(shuffled) * share)
    return sorted(shuffled[cut:].tolist()), sorted(shuffled[:cut].tolist())


def training_rows(frame, variant):
    return frame[frame["judged"]] if variant == "B" else frame


def fit(fit_frame, valid_frame, features, params, variant, callbacks=(), n_estimators=None, verbose=False):
    rows = training_rows(fit_frame, variant)
    x, y = rows[features], rows["label"]
    model = lgb.LGBMRanker(**{**FIXED, **params, **({"n_estimators": n_estimators} if n_estimators else {})})
    model.fit(
        x, y, group=group_sizes(rows),
        eval_X=(x, valid_frame[features]), eval_y=(y, valid_frame["label"]),
        eval_group=[group_sizes(rows), group_sizes(valid_frame)],
        eval_names=["train", "valid"], eval_at=[10],
        callbacks=[lgb.early_stopping(STOP_AFTER, verbose=verbose), *callbacks],
    )
    return model


def validation_score(model):
    return model.best_score_["valid"]["ndcg@10"]


def curves(model):
    return {"train": model.evals_result_["train"]["ndcg@10"], "valid": model.evals_result_["valid"]["ndcg@10"]}


def select_params(fit_frame, valid_frame, features, variant, grid=GRID, n_estimators=None, progress=lambda x: x):
    scored = [
        (validation_score(fit(fit_frame, valid_frame, features, params, variant, n_estimators=n_estimators)), params)
        for params in progress(grid)
    ]
    return max(scored, key=lambda pair: pair[0])


def ranked_ids(frame, scores):
    order = np.argsort(-np.asarray(scores), kind="stable")
    return frame["product_id"].to_numpy()[order].tolist()


def ndcg_by_query(frame, scores, gains_by_query, k=10):
    frame = frame.assign(score=np.asarray(scores))
    return {
        int(query_id): ndcg_at_k(ranked_ids(rows, rows["score"]), gains_by_query[query_id], k)
        for query_id, rows in frame.groupby("query_id", sort=False)
    }
