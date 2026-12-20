import sys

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
from searchit.eval.metrics import ndcg_at_k
from searchit.hybrid import fuse

KS = [10, 50, 100, 200, 300, 500, 1000]


def main(text, word):
    products, queries = load_products(), load_queries()
    qid = int(queries.loc[queries["query"] == text, "query_id"].iloc[0])
    gains = gains_by_query(load_labels())[qid]
    name_of = dict(zip(products["product_id"], products["product_name"], strict=True))
    relevant = {p for p, g in gains.items() if g > 0}
    with_word = {p for p in relevant if word in name_of[p].lower()}
    print(f'"{text}": labeled {len(gains)}, Exact {sum(g == 2 for g in gains.values())}, '
          f'Partial {sum(g == 1 for g in gains.values())}; relevant with "{word}" in the name: {len(with_word)}')
    dense_config, hybrid_config = load_config("dense"), load_config("hybrid")
    ids, vectors = load_vectors(vectors_path(dense_config["model"], dense_config["description_words"]))
    dense = DenseRetriever(load_model(dense_config["model"], dense_config["max_seq_length"]),
                           DenseIndex(ids, vectors), dense_config["query_prefix"])
    depth = hybrid_config["depth"]
    bm25_list, dense_list = build_index(products).search(text, k=depth), dense.search(text, depth)
    lists = {"BM25": bm25_list, "dense": dense_list,
             "hybrid": fuse(bm25_list, dense_list, hybrid_config["k"], hybrid_config["dense_weight"], depth)}
    print(f'\nrelevant products inside the top k ("{word}" ones in brackets); last column: oracle NDCG@10 of the hybrid top k')
    print("| k | BM25 | dense | hybrid | hybrid oracle NDCG@10 |\n|---|---|---|---|---|")
    for k in KS:
        cells = [f"{len(relevant & set(lists[s][:k]))} ({len(with_word & set(lists[s][:k]))})" for s in lists]
        best_first = sorted(lists["hybrid"][:k], key=lambda p: -gains.get(p, 0))
        print(f"| {k} | " + " | ".join(cells) + f" | {ndcg_at_k(best_first, gains, 10):.3f} |")


main(*(sys.argv[1:3] or ["oriental vanity", "vanity"]))
