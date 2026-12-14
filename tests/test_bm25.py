import numpy as np
import pandas as pd
from pytest import approx

from searchit.bm25 import BM25Index, feature_values, product_text, tokenize

DOCS = ["black leather sofa", "sofa cover set for grey sofa", "oak coffee table with glass top"]


def make_index():
    return BM25Index([1, 2, 3], [tokenize(d) for d in DOCS])


def test_tokenize():
    assert tokenize("All-Clad Pizza, 5 Drawer") == ["all", "clad", "pizza", "5", "drawer"]
    assert tokenize(np.nan) == []


def test_hand_example_scores():
    scores = make_index().scores(tokenize("black sofa"))
    assert scores == approx([1.7693, 0.6309, 0.0], abs=1e-3)


def test_search_orders_and_drops_zero_scores():
    assert make_index().search("black sofa") == [1, 2]


def test_search_respects_k():
    assert make_index().search("black sofa", k=1) == [1]


def test_unknown_and_empty_query():
    index = make_index()
    assert index.search("zzzz") == []
    assert index.search("") == []


def test_feature_values_keeps_only_selected():
    text = "color : black|junk|style:modern|weight:3|:x|primarymaterial : oak wood"
    assert feature_values(text) == ["black", "modern", "oak", "wood"]
    assert feature_values(np.nan) == []


def row(**kw):
    base = {"product_name": "red sofa", "product_class": "Sofas",
            "category hierarchy": "Furniture / Sofas", "product_description": "very soft",
            "product_features": "color : red"}
    return pd.Series({**base, **kw})


def test_product_text_repeats_name_three_times():
    tokens = product_text(row())
    assert tokens[:6] == ["red", "sofa"] * 3
    assert "soft" in tokens and "furniture" in tokens
    assert tokens.count("red") == 3


def test_product_text_with_features_adds_values():
    assert product_text(row(), with_features=True).count("red") == 4


def test_product_text_tolerates_missing_fields():
    tokens = product_text(row(product_class=np.nan, product_description=np.nan, product_features=np.nan))
    assert tokens[:2] == ["red", "sofa"]
