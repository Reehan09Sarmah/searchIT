
from run_hybrid import (
    DEPTH,
    GRID,
    MODELS,
    curve_tables,
    paired_row,
    row,
    score_all,
    shortlist_size,
    tune_hybrid,
)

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
from searchit.eval.metrics import mean_skipping_none
from searchit.eval.split import query_folds

WEIGHTS = (0.5, 0.75, 1.0, 1.5, 2.0)
POSTHOC_KS = (150, 200, 300)
EXTENDED = GRID + [(k, w) for k in POSTHOC_KS for w in WEIGHTS]


def main():
    products, queries = load_products(), load_queries()
    gains = gains_by_query(load_labels())
    query_text = dict(zip(queries["query_id"], queries["query"], strict=True))
    ids = sorted(gains)
    folds = query_folds(ids)
    dense_config = load_config("dense")
    bm25 = build_index(products)
    bm25_rank = {q: bm25.search(query_text[q], k=DEPTH) for q in ids}
    stored_ids, vectors = load_vectors(vectors_path(MODELS[0], dense_config["description_words"]))
    retriever = DenseRetriever(load_model(MODELS[0], dense_config["max_seq_length"]),
                               DenseIndex(stored_ids, vectors), dense_config["query_prefix"])
    dense_rank = {q: retriever.search(query_text[q], DEPTH) for q in ids}

    print("POST-HOC, NOT PRE-REGISTERED: RRF k = 150, 200, 300 added to the grid (bge-small hybrid)\n")
    pre, _, chosen_pre, _, _ = tune_hybrid(bm25_rank, dense_rank, query_text, gains, ids, folds, GRID)
    ext, ext_rank, chosen_ext, overall, table = tune_hybrid(bm25_rank, dense_rank, query_text, gains, ids, folds, EXTENDED)
    bm25_scores = score_all(bm25_rank, query_text, gains, ids)
    print("| system | capped Recall@500 | Recall@500 | NDCG@10 |\n|---|---|---|---|")
    print(row("BM25", bm25_scores, folds))
    print(row("hybrid, pre-registered grid (k up to 100)", pre, folds))
    print(row("**hybrid, extended grid (k up to 300), post-hoc**", ext, folds))
    print("\nmean capped Recall@500 over all queries, descriptive (rows k, columns dense weight " + str(WEIGHTS) + ")")
    for k in sorted({k for k, _ in EXTENDED}):
        print(f"k = {k:>3}: " + "  ".join(f"{mean_skipping_none(table[(k, w)]['capped_recall'].values()):.4f}" for w in WEIGHTS))
    print("\nper query, all queries (95% bootstrap interval)")
    print("| comparison | metric | mean diff | 95% CI | improved | worse | same |\n|---|---|---|---|---|---|---|")
    print("\n".join(paired_row("extended grid minus pre-registered grid", pre, ext)))
    print("\n".join(paired_row("extended grid minus BM25", bm25_scores, ext)))
    print(f"\nchosen per fold, pre-registered grid: {chosen_pre}")
    print(f"chosen per fold, extended grid: {chosen_ext}; on all queries: {overall}")
    oracle = curve_tables("post-hoc hybrid, extended grid", ext_rank, query_text, gains, folds)
    print(f"\nshortlist rule on the post-hoc hybrid: smallest k within 0.01 of k=1000 -> {shortlist_size(oracle)}")


if __name__ == "__main__":
    main()
