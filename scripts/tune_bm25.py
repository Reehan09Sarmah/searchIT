import numpy as np

from searchit.bm25 import BM25Index, product_text
from searchit.data import gains_by_query, load_labels, load_products, load_queries
from searchit.eval.compare import paired_comparison
from searchit.eval.metrics import mean_skipping_none
from searchit.eval.run import per_query_scores
from searchit.eval.split import query_folds
from searchit.eval.tune import best_config

K1S = [0.8, 1.0, 1.2, 1.5, 1.8, 2.0]
BS = [0.3, 0.45, 0.6, 0.75, 0.9]
DEFAULT = (1.5, 0.75)
OBJECTIVES = ["ndcg", "capped_recall"]


def mean_std(values):
    return f"{np.mean(values):.3f} ± {np.std(values):.3f}"


def main():
    products = load_products()
    queries = load_queries()
    gains = gains_by_query(load_labels())
    query_text = dict(zip(queries["query_id"], queries["query"]))
    ids = sorted(gains)
    folds = query_folds(ids)
    docs = [product_text(row, with_features=True) for _, row in products.iterrows()]
    index = BM25Index(products["product_id"], docs)

    table = {}
    for k1 in K1S:
        for b in BS:
            index.k1, index.b = k1, b
            table[(k1, b)] = per_query_scores(index.search, query_text, gains, ids, 500, 10)

    print("grid, mean NDCG@10 over ALL queries (diagnostic only; rows k1, columns b)")
    print("k1\\b " + " ".join(f"{b:>6}" for b in BS))
    for k1 in K1S:
        print(f"{k1:>5} " + " ".join(f"{mean_skipping_none(table[(k1, b)]['ndcg'].values()):6.3f}" for b in BS))

    tuned_per_query = {}
    for objective in OBJECTIVES:
        chosen, scores = [], {m: {} for m in table[DEFAULT]}
        for train, test in folds:
            config = best_config(table, train, objective)
            chosen.append(config)
            for metric, per_q in scores.items():
                per_q.update({q: table[config][metric][q] for q in test})
        tuned_per_query[objective] = scores
        print(f"\nselected on train folds by {objective}: " + ", ".join(f"fold {i + 1}: k1={c[0]} b={c[1]}" for i, c in enumerate(chosen)))

    print("\ntest-fold results (mean ± std over 5 folds)")
    print("| setting | capped Recall@500 | NDCG@10 |")
    print("|---|---|---|")
    rows = {f"default k1={DEFAULT[0]}, b={DEFAULT[1]}": table[DEFAULT]}
    rows.update({f"tuned for {o}": tuned_per_query[o] for o in OBJECTIVES})
    for name, scores in rows.items():
        cells = []
        for metric in ("capped_recall", "ndcg"):
            per_fold = [mean_skipping_none(scores[metric][q] for q in test) for _, test in folds]
            cells.append(mean_std(per_fold))
        print(f"| {name} | {cells[0]} | {cells[1]} |")

    print("\ntuned minus default, per query (all queries)")
    print("| tuned for | metric | mean diff | 95% CI | improved | worse | same |")
    print("|---|---|---|---|---|---|---|")
    for o in OBJECTIVES:
        for metric in ("capped_recall", "ndcg"):
            r = paired_comparison(table[DEFAULT][metric], tuned_per_query[o][metric])
            print(f"| {o} | {metric} | {r['mean_diff']:+.4f} | [{r['ci_low']:+.4f}, {r['ci_high']:+.4f}] "
                  f"| {r['improved']:.1%} | {r['worse']:.1%} | {r['same']:.1%} |")

    print("\nbest single setting on ALL queries (reference only, optimistic):")
    for o in OBJECTIVES:
        print(f"  by {o}: {best_config(table, ids, o)}")


main()
