import numpy as np
import pandas as pd

from searchit.serve import Searcher, rerank_ids


def by_length(query, documents, max_tokens):
    return np.array([float(len(d)) for d in documents])


def test_only_the_first_products_are_reranked_and_the_rest_keep_rrf_order():
    ordered, scores = rerank_ids(by_length, "q", [1, 2, 3, 4, 5], ["a", "aaa", "aa", "aaaaaa", "aaaaaaa"], 128, 3)
    assert ordered == [2, 3, 1, 4, 5]
    assert set(scores) == {1, 2, 3}


class Index:
    def search(self, vector, depth):
        return list(range(1, 13))


class Retriever:
    index = Index()

    def encode_query(self, query):
        return None


class Words:
    def search(self, query, depth):
        return list(range(1, 13))


def test_search_returns_ten_products_with_name_class_and_score():
    products = pd.DataFrame({
        "product_id": range(1, 13),
        "product_name": ["n" * 20 * i for i in range(1, 13)],
        "product_class": ["Chairs"] * 11 + [np.nan],
        "category hierarchy": np.nan, "product_features": np.nan, "product_description": np.nan,
    })
    hybrid = {"depth": 100, "k": 100, "dense_weight": 0.75}
    searcher = Searcher(Words(), Retriever(), hybrid, by_length, products, 100, {"tokens": 128, "products": 30})
    found, times = searcher.search("chair")
    assert [r["product_id"] for r in found] == list(range(12, 2, -1))
    assert found[0]["class"] == "" and found[1]["class"] == "Chairs"
    assert all(0 < r["score"] <= 1 for r in found)
    assert set(times) == {"BM25", "search to vector", "dense search", "RRF", "reranker"}
