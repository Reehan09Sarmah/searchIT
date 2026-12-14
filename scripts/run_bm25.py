from searchit.bm25 import BM25Index, product_text
from searchit.data import gains_by_query, load_labels, load_products, load_queries
from searchit.eval.compare import paired_comparison
from searchit.eval.run import evaluate, per_query_scores
from searchit.eval.split import query_folds

VARIANTS = {
    "(a) name x3 + class + category + description": False,
    "(b) (a) + selected feature values": True,
}


def fmt(result, name):
    return f"{result[name]['mean']:.3f} ± {result[name]['std']:.3f}"


def main():
    products = load_products()
    queries = load_queries()
    gains = gains_by_query(load_labels())
    query_text = dict(zip(queries["query_id"], queries["query"]))
    folds = query_folds(sorted(gains))
    per_query = {}
    print("| variant | capped Recall@500 | Recall@500 | NDCG@10 |")
    print("|---|---|---|---|")
    for label, with_features in VARIANTS.items():
        docs = [product_text(row, with_features) for _, row in products.iterrows()]
        index = BM25Index(products["product_id"], docs)
        result = evaluate(index.search, query_text, gains, folds)
        per_query[label] = per_query_scores(index.search, query_text, gains, sorted(gains), 500, 10)
        print(f"| {label} | {fmt(result, 'capped_recall')} | {fmt(result, 'recall')} | {fmt(result, 'ndcg')} |")
    a, b = (per_query[label] for label in VARIANTS)
    print("\n(b) minus (a), per query, all queries:")
    print("| metric | queries | mean diff | 95% CI | improved | worse | same |")
    print("|---|---|---|---|---|---|---|")
    for metric in ("capped_recall", "ndcg"):
        r = paired_comparison(a[metric], b[metric])
        print(f"| {metric} | {r['n']} | {r['mean_diff']:+.4f} | [{r['ci_low']:+.4f}, {r['ci_high']:+.4f}] "
              f"| {r['improved']:.1%} | {r['worse']:.1%} | {r['same']:.1%} |")


main()
