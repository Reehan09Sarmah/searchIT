import numpy as np

from searchit.eval.metrics import (
    mean_skipping_none,
    ndcg_at_k,
    recall_at_k,
    recall_capped_at_k,
    relevant_ids,
)


def per_query_scores(rank_fn, queries, gains_by_query, query_ids, k_recall, k_ndcg):
    scores = {"recall": {}, "capped_recall": {}, "ndcg": {}}
    for qid in query_ids:
        ranked = rank_fn(queries[qid])
        gains = gains_by_query[qid]
        relevant = relevant_ids(gains)
        scores["recall"][qid] = recall_at_k(ranked, relevant, k_recall)
        scores["capped_recall"][qid] = recall_capped_at_k(ranked, relevant, k_recall)
        scores["ndcg"][qid] = ndcg_at_k(ranked, gains, k_ndcg)
    return scores


def _fold_scores(rank_fn, queries, gains_by_query, test_ids, k_recall, k_ndcg):
    scores = per_query_scores(rank_fn, queries, gains_by_query, test_ids, k_recall, k_ndcg)
    return {name: mean_skipping_none(values.values()) for name, values in scores.items()}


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


def recall_curve(rank_fn, queries, gains_by_query, folds, ks, min_gain=1):
    rankings = {}
    per_fold = []
    for _, test in folds:
        row = {k: [] for k in ks}
        for qid in test:
            if qid not in rankings:
                rankings[qid] = rank_fn(queries[qid])
            relevant = relevant_ids(gains_by_query[qid], min_gain)
            for k in ks:
                row[k].append(recall_at_k(rankings[qid], relevant, k))
        per_fold.append({k: mean_skipping_none(v) for k, v in row.items()})
    return {
        k: {
            "mean": float(np.mean([f[k] for f in per_fold])),
            "std": float(np.std([f[k] for f in per_fold])),
            "folds": [f[k] for f in per_fold],
        }
        for k in ks
    }


def oracle_ndcg_curve(rank_fn, queries, gains_by_query, folds, ks, k_ndcg=10):
    rankings = {}
    per_fold = []
    for _, test in folds:
        row = {k: [] for k in ks}
        for qid in test:
            if qid not in rankings:
                rankings[qid] = rank_fn(queries[qid])
            gains = gains_by_query[qid]
            for k in ks:
                best_first = sorted(rankings[qid][:k], key=lambda pid: -gains.get(pid, 0))
                row[k].append(ndcg_at_k(best_first, gains, k_ndcg))
        per_fold.append({k: mean_skipping_none(v) for k, v in row.items()})
    return {
        k: {
            "mean": float(np.mean([f[k] for f in per_fold])),
            "std": float(np.std([f[k] for f in per_fold])),
            "folds": [f[k] for f in per_fold],
        }
        for k in ks
    }
