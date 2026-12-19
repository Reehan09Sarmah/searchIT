def rrf(ranked_lists, weights, k=60):
    scores = {}
    for ranked, weight in zip(ranked_lists, weights, strict=True):
        for rank, product_id in enumerate(ranked, start=1):
            scores[product_id] = scores.get(product_id, 0.0) + weight / (k + rank)
    return sorted(scores, key=lambda product_id: (-scores[product_id], product_id))


def fuse(bm25_ranked, dense_ranked, k=60, dense_weight=1.0, depth=1000):
    return rrf([bm25_ranked, dense_ranked], [1.0, dense_weight], k)[:depth]
