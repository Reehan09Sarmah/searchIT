import time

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
from searchit.eval.compare import overlap_counts, paired_comparison
from searchit.eval.metrics import mean_skipping_none, relevant_ids
from searchit.eval.run import per_query_scores
from searchit.eval.split import query_folds
from searchit.eval.tune import best_config

MODELS = ["BAAI/bge-small-en-v1.5", "BAAI/bge-base-en-v1.5"]
METRICS = ("capped_recall", "recall", "ndcg")


def fold_mean_std(scores, folds, metric):
    per_fold = [mean_skipping_none(scores[metric][q] for q in test) for _, test in folds]
    return f"{np.mean(per_fold):.3f} ± {np.std(per_fold):.3f}"


def row(name, scores, folds):
    return f"| {name} | " + " | ".join(fold_mean_std(scores, folds, m) for m in METRICS) + " |"


def rank_all(search, query_text, ids):
    return {qid: search(query_text[qid]) for qid in ids}


def scores_from(rankings, query_text, gains, ids):
    return per_query_scores(lambda text: rankings[text], query_text, gains, ids, 500, 10)


def main():
    products = load_products()
    queries = load_queries()
    gains = gains_by_query(load_labels())
    query_text = dict(zip(queries["query_id"], queries["query"]))
    ids = sorted(gains)
    folds = query_folds(ids)
    dense_config = load_config("dense")
    words = dense_config["description_words"]

    bm25_index = build_index(products)
    bm25_rank = rank_all(bm25_index.search, query_text, ids)
    bm25_scores = scores_from({query_text[q]: r for q, r in bm25_rank.items()}, query_text, gains, ids)

    print("| system | capped Recall@500 | Recall@500 | NDCG@10 |")
    print("|---|---|---|---|")
    print(row("BM25 (configs/bm25.yaml)", bm25_scores, folds))
    notes, comparisons, comparisons_prefix, overlaps, tuned_by_model = [], [], [], [], {}
    for model_name in MODELS:
        path = vectors_path(model_name, words)
        if not path.exists():
            notes.append(f"skipped {model_name}: {path.name} not found")
            continue
        short = model_name.split("/")[-1]
        stored_ids, vectors = load_vectors(path)
        dense_index = DenseIndex(stored_ids, vectors)
        model = load_model(model_name, dense_config["max_seq_length"])
        table, rankings, seconds = {}, {}, {}
        for prefix in (True, False):
            retriever = DenseRetriever(model, dense_index, prefix)
            start = time.perf_counter()
            rankings[prefix] = rank_all(retriever.search, query_text, ids)
            seconds[prefix] = (time.perf_counter() - start) / len(ids) * 1000
            table[prefix] = scores_from({query_text[q]: r for q, r in rankings[prefix].items()}, query_text, gains, ids)
            print(row(f"{short}, query prefix {'on' if prefix else 'off'}", table[prefix], folds))
        chosen = [best_config(table, train, "ndcg") for train, _ in folds]
        tuned = {m: {} for m in METRICS}
        tuned_rank = {}
        for (_, test), prefix in zip(folds, chosen):
            for metric in METRICS:
                tuned[metric].update({q: table[prefix][metric][q] for q in test})
            tuned_rank.update({q: rankings[prefix][q] for q in test})
        print(row(f"**{short}, prefix chosen on train folds**", tuned, folds))
        tuned_by_model[short] = tuned
        for metric in METRICS:
            comparisons_prefix.append((short, metric, paired_comparison(table[False][metric], table[True][metric])))
        notes.append(f"{short}: prefix chosen per fold (on = True): {chosen}; ms per query (encode + search) on/off: "
                     f"{seconds[True]:.1f}/{seconds[False]:.1f}")
        for metric in ("capped_recall", "ndcg"):
            comparisons.append((short, metric, paired_comparison(bm25_scores[metric], tuned[metric])))
        for label, min_gain in (("Exact + Partial", 1), ("Exact only", 2)):
            totals = {"a_only": 0, "both": 0, "b_only": 0, "neither": 0}
            shares = {key: [] for key in totals}
            for qid in ids:
                relevant = relevant_ids(gains[qid], min_gain)
                if not relevant:
                    continue
                counts = overlap_counts(tuned_rank[qid], bm25_rank[qid], relevant, 500)
                for key in totals:
                    totals[key] += counts[key]
                    shares[key].append(counts[key] / len(relevant))
            overlaps.append((short, label, totals, {key: float(np.mean(v)) for key, v in shares.items()}))

    if len(tuned_by_model) == 2:
        small, base = tuned_by_model.values()
        print("\nbge-base minus bge-small (prefix chosen on train folds), per query, all queries")
        print("| metric | mean diff | 95% CI | improved | worse | same |")
        print("|---|---|---|---|---|---|")
        for metric in ("capped_recall", "ndcg"):
            r = paired_comparison(small[metric], base[metric])
            print(f"| {metric} | {r['mean_diff']:+.4f} | [{r['ci_low']:+.4f}, {r['ci_high']:+.4f}] "
                  f"| {r['improved']:.1%} | {r['worse']:.1%} | {r['same']:.1%} |")

    print("\nquery prefix on minus off, per query, all queries")
    print("| model | metric | mean diff | 95% CI | improved | worse | same |")
    print("|---|---|---|---|---|---|---|")
    for short, metric, r in comparisons_prefix:
        print(f"| {short} | {metric} | {r['mean_diff']:+.4f} | [{r['ci_low']:+.4f}, {r['ci_high']:+.4f}] "
              f"| {r['improved']:.1%} | {r['worse']:.1%} | {r['same']:.1%} |")

    print("\ndense (chosen prefix) minus BM25, per query, all queries")
    print("| model | metric | mean diff | 95% CI | improved | worse | same |")
    print("|---|---|---|---|---|---|---|")
    for short, metric, r in comparisons:
        print(f"| {short} | {metric} | {r['mean_diff']:+.4f} | [{r['ci_low']:+.4f}, {r['ci_high']:+.4f}] "
              f"| {r['improved']:.1%} | {r['worse']:.1%} | {r['same']:.1%} |")

    print("\noverlap of relevant products found in the top 500 (a = dense, b = BM25)")
    print("| model | relevant | dense only | both | BM25 only | neither | (per-query average: dense only / both / BM25 only / neither) |")
    print("|---|---|---|---|---|---|---|")
    for short, label, t, s in overlaps:
        total = sum(t.values())
        print(f"| {short} | {label} | {t['a_only']:,} ({t['a_only'] / total:.1%}) | {t['both']:,} ({t['both'] / total:.1%}) "
              f"| {t['b_only']:,} ({t['b_only'] / total:.1%}) | {t['neither']:,} ({t['neither'] / total:.1%}) "
              f"| {s['a_only']:.1%} / {s['both']:.1%} / {s['b_only']:.1%} / {s['neither']:.1%} |")
    print()
    for note in notes:
        print(note)


main()
