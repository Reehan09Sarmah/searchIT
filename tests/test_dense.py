import numpy as np
import pandas as pd
from pytest import approx

from searchit.dense import (
    QUERY_PREFIX,
    DenseIndex,
    DenseRetriever,
    dense_text,
    feature_values,
    load_vectors,
    save_vectors,
)


def row(**kw):
    base = {
        "product_name": "boltongate 5 drawer dresser",
        "product_class": "Dressers & Chests",
        "category hierarchy": "Furniture / Bedroom Furniture / Dressers & Chests",
        "product_description": "a classic look for your bedroom",
        "product_features": "style : traditional|color : cherry|junk : x|material : wood|producttype : dresser",
    }
    return pd.Series({**base, **kw})


def test_feature_values_fixed_order_and_deduplicated():
    text = "style : cherry|color : cherry|producttype : dresser|material : wood|color : brown|weight:3"
    assert feature_values(text) == ["cherry", "brown", "wood", "dresser"]
    assert feature_values(np.nan) == []


def test_dense_text_order():
    text = dense_text(row())
    assert text == (
        "boltongate 5 drawer dresser. Dressers & Chests. "
        "Furniture / Bedroom Furniture / Dressers & Chests. "
        "cherry, wood, traditional, dresser. a classic look for your bedroom"
    )


def test_description_is_cut_to_given_words():
    assert dense_text(row(product_description="one two three four five"), 3).endswith(". one two three")
    assert dense_text(row(product_description="one two"), 0).endswith("dresser")


def test_missing_fields_do_not_crash():
    text = dense_text(row(product_class=np.nan, product_description=np.nan, product_features=np.nan))
    assert text == "boltongate 5 drawer dresser. Furniture / Bedroom Furniture / Dressers & Chests"


def unit(vectors):
    vectors = np.asarray(vectors, dtype="float32")
    return vectors / np.linalg.norm(vectors, axis=1, keepdims=True)


def test_index_search_matches_brute_force():
    vectors = unit(np.random.default_rng(0).normal(size=(50, 8)))
    ids = list(range(100, 150))
    query = unit([np.random.default_rng(1).normal(size=8)])[0]
    expected = [ids[i] for i in np.argsort(-(vectors @ query))[:5]]
    assert DenseIndex(ids, vectors).search(query, 5) == expected


def test_index_returns_all_when_fewer_than_k():
    vectors = unit([[1, 0], [0, 1]])
    assert len(DenseIndex([1, 2], vectors).search(np.array([1.0, 0.0], dtype="float32"), 10)) == 2


class FakeModel:
    def __init__(self):
        self.seen = []

    def encode(self, text, **kwargs):
        self.seen.append(text)
        return np.array([1.0, 0.0], dtype="float32")


def test_prefix_is_added_to_queries_only_when_on():
    index = DenseIndex([1, 2], unit([[1, 0], [0, 1]]))
    model = FakeModel()
    assert DenseRetriever(model, index, True).search("sofa", 1) == [1]
    DenseRetriever(model, index, False).search("sofa", 1)
    assert model.seen == [QUERY_PREFIX + "sofa", "sofa"]


def test_save_and_load_keep_order(tmp_path):
    vectors = unit(np.random.default_rng(0).normal(size=(4, 3)))
    save_vectors(tmp_path / "v.npz", [9, 3, 5, 1], vectors, {"seconds": 1.5})
    ids, loaded = load_vectors(tmp_path / "v.npz")
    assert list(ids) == [9, 3, 5, 1]
    assert loaded == approx(vectors)
    assert (tmp_path / "v.json").exists()
