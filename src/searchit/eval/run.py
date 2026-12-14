import numpy as np

from searchit.eval.metrics import (
    mean_skipping_none,
    ndcg_at_k,
    recall_at_k,
    recall_capped_at_k,
    relevant_ids,
)


def _fold_scores(rank_fn, queries, gains_by_query, test_ids, k_recall, k_ndcg):
    scores = {"recall": [], "capped_recall": [], "ndcg": []}
    for qid in test_ids:
        ranked = rank_fn(queries[qid])
        gains = gains_by_query[qid]
        relevant = relevant_ids(gains)
        scores["recall"].append(recall_at_k(ranked, relevant, k_recall))
        scores["capped_recall"].append(recall_capped_at_k(ranked, relevant, k_recall))
        scores["ndcg"].append(ndcg_at_k(ranked, gains, k_ndcg))
    return {name: mean_skipping_none(values) for name, values in scores.items()}


def evaluate(rank_fn, queries, gains_by_query, folds, k_recall=500, k_ndcg=10):
    per_fold = [
        _fold_scores(rank_fn, queries, gains_by_query, test, k_recall, k_ndcg)
        for _, test in folds
    ]
    return {
        name: {
            "mean": float(np.mean([f[name] for f in per_fold])),
            "std": float(np.std([f[name] for f in per_fold])),
            "folds": [f[name] for f in per_fold],
        }
        for name in per_fold[0]
    }
