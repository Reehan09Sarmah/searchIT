import numpy as np

from searchit.bm25 import build_index
from searchit.config import load_config
from searchit.data import gains_by_query, load_labels, load_products, load_queries
from searchit.dense import (
    DenseIndex,
    DenseRetriever,
    load_model,
    load_vectors,
    vectors_path,
)
from searchit.eval.compare import paired_comparison
from searchit.eval.metrics import mean_skipping_none
from searchit.eval.run import oracle_ndcg_curve, per_query_scores, recall_curve
from searchit.eval.split import query_folds
from searchit.eval.tune import best_config
from searchit.hybrid import fuse

MODELS = ["BAAI/bge-small-en-v1.5", "BAAI/bge-base-en-v1.5"]
METRICS = ("capped_recall", "recall", "ndcg")
DEPTH = 1000
GRID = [(60, 1.0)] + [(k, w) for k in (10, 30, 60, 100) for w in (0.5, 0.75, 1.0, 1.5, 2.0) if (k, w) != (60, 1.0)]
RECALL_KS = [50, 100, 200, 300, 500, 1000]
ORACLE_KS = [10, 20, 50, 100, 200, 300, 500, 1000]
KEEP_FLOOR = 0.01
SHORTLIST_TOLERANCE = 0.01


def mean_std(scores, folds, metric):
    per_fold = [mean_skipping_none(scores[metric][q] for q in test) for _, test in folds]
    return f"{np.mean(per_fold):.3f} ± {np.std(per_fold):.3f}"


def row(name, scores, folds):
    return f"| {name} | " + " | ".join(mean_std(scores, folds, m) for m in METRICS) + " |"


def score_all(rankings, query_text, gains, ids):
    by_text = {query_text[q]: rankings[q] for q in ids}
    return per_query_scores(lambda text: by_text[text], query_text, gains, ids, 500, 10)


def paired_row(label, a, b):
    out = []
    for metric in ("capped_recall", "ndcg"):
        r = paired_comparison(a[metric], b[metric])
        out.append(f"| {label} | {metric} | {r['mean_diff']:+.4f} | [{r['ci_low']:+.4f}, {r['ci_high']:+.4f}] "
                   f"| {r['improved']:.1%} | {r['worse']:.1%} | {r['same']:.1%} |")
    return out


def tune_hybrid(bm25_rank, dense_rank, query_text, gains, ids, folds, grid=GRID):
    table, fused = {}, {}
    for k, weight in grid:
        fused[(k, weight)] = {q: fuse(bm25_rank[q], dense_rank[q], k, weight, DEPTH) for q in ids}
        table[(k, weight)] = score_all(fused[(k, weight)], query_text, gains, ids)
    chosen = [best_config(table, train, "capped_recall") for train, _ in folds]
    tuned = {m: {} for m in METRICS}
    tuned_rank = {}
    for (_, test), config in zip(folds, chosen, strict=True):
        for metric in METRICS:
            tuned[metric].update({q: table[config][metric][q] for q in test})
        tuned_rank.update({q: fused[config][q] for q in test})
    return tuned, tuned_rank, chosen, best_config(table, ids, "capped_recall"), table


def curve_tables(label, rankings, query_text, gains, folds):
    by_text = {query_text[q]: r for q, r in rankings.items()}
    rank_fn = lambda text: by_text[text]
    plain = recall_curve(rank_fn, query_text, gains, folds, RECALL_KS, 1)
    exact = recall_curve(rank_fn, query_text, gains, folds, RECALL_KS, 2)
    oracle = oracle_ndcg_curve(rank_fn, query_text, gains, folds, ORACLE_KS)
    print(f"\n{label}: recall vs k")
    print("| k | Recall@k | Exact-only Recall@k |\n|---|---|---|")
    for k in RECALL_KS:
        print(f"| {k} | {plain[k]['mean']:.3f} ± {plain[k]['std']:.3f} | {exact[k]['mean']:.3f} ± {exact[k]['std']:.3f} |")
    print(f"\n{label}: oracle NDCG@10")
    print("| k | oracle NDCG@10 |\n|---|---|")
    for k in ORACLE_KS:
        print(f"| {k} | {oracle[k]['mean']:.3f} ± {oracle[k]['std']:.3f} |")
    return {k: oracle[k]["mean"] for k in ORACLE_KS}


def shortlist_size(oracle, tolerance=SHORTLIST_TOLERANCE):
    return min(k for k in oracle if oracle[1000] - oracle[k] <= tolerance)


def main():
    products, queries = load_products(), load_queries()
    gains = gains_by_query(load_labels())
    query_text = dict(zip(queries["query_id"], queries["query"], strict=True))
    ids = sorted(gains)
    folds = query_folds(ids)
    dense_config = load_config("dense")
    bm25 = build_index(products)
    bm25_rank = {q: bm25.search(query_text[q], k=DEPTH) for q in ids}
    bm25_scores = score_all(bm25_rank, query_text, gains, ids)

    print("| system | capped Recall@500 | Recall@500 | NDCG@10 |\n|---|---|---|---|")
    print(row("BM25 (configs/bm25.yaml)", bm25_scores, folds))
    results, notes, paired = {}, [], []
    for model_name in MODELS:
        short = model_name.split("/")[-1]
        stored_ids, vectors = load_vectors(vectors_path(model_name, dense_config["description_words"]))
        retriever = DenseRetriever(load_model(model_name, dense_config["max_seq_length"]),
                                   DenseIndex(stored_ids, vectors), dense_config["query_prefix"])
        dense_rank = {q: retriever.search(query_text[q], DEPTH) for q in ids}
        dense_scores = score_all(dense_rank, query_text, gains, ids)
        tuned, tuned_rank, chosen, overall, _ = tune_hybrid(bm25_rank, dense_rank, query_text, gains, ids, folds)
        print(row(f"{short} alone (prefix on)", dense_scores, folds))
        print(row(f"**hybrid, BM25 + {short}**", tuned, folds))
        results[short] = (tuned, tuned_rank)
        paired += paired_row(f"{short} hybrid minus BM25", bm25_scores, tuned)
        paired += paired_row(f"{short} hybrid minus {short} alone", dense_scores, tuned)
        notes.append(f"{short}: (k, dense weight) chosen per fold: {chosen}; chosen on all queries: {overall}")

    small, base = results.values()
    paired += paired_row("bge-base hybrid minus bge-small hybrid", small[0], base[0])
    print("\npaired, per query, all queries (95% bootstrap interval)")
    print("| comparison | metric | mean diff | 95% CI | improved | worse | same |\n|---|---|---|---|---|---|---|")
    print("\n".join(paired))

    r = paired_comparison(small[0]["capped_recall"], base[0]["capped_recall"])
    keep = r["ci_low"] > 0 and r["mean_diff"] >= KEEP_FLOOR
    print(f"\nrule: keep bge-base only if CI low > 0 and mean gain >= {KEEP_FLOOR}: "
          f"CI low {r['ci_low']:+.4f}, mean {r['mean_diff']:+.4f} -> {'KEEP bge-base' if keep else 'USE bge-small'}")
    for short, (_, tuned_rank) in results.items():
        oracle = curve_tables(f"hybrid with {short}", tuned_rank, query_text, gains, folds)
        gaps = ", ".join(f"{k}: {oracle[1000] - oracle[k]:.4f}" for k in ORACLE_KS)
        print(f"\nshortlist rule ({short}): oracle at 1000 = {oracle[1000]:.4f}; gap to 1000 by k: {gaps}"
              f" -> smallest k within {SHORTLIST_TOLERANCE}: {shortlist_size(oracle)}")
    print()
    print("\n".join(notes))


if __name__ == "__main__":
    main()
