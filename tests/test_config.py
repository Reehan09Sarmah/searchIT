import pandas as pd

from searchit.bm25 import build_index
from searchit.config import load_config

PRODUCTS = pd.DataFrame({
    "product_id": [1, 2],
    "product_name": ["red sofa", "blue chair"],
    "product_class": ["Sofas", "Chairs"],
    "category hierarchy": ["Furniture", "Furniture"],
    "product_description": ["soft", "hard"],
    "product_features": ["color : crimson", "color : navy"],
})


def test_repo_config_values():
    config = load_config("bm25")
    assert (config["k1"], config["b"], config["variant"]) == (1.8, 0.45, "b")


def test_build_index_uses_config_parameters():
    index = build_index(PRODUCTS, {"k1": 1.2, "b": 0.3, "variant": "a"})
    assert (index.k1, index.b) == (1.2, 0.3)


def test_variant_b_adds_feature_values():
    assert build_index(PRODUCTS, {"k1": 1.5, "b": 0.75, "variant": "a"}).search("crimson") == []
    assert build_index(PRODUCTS, {"k1": 1.5, "b": 0.75, "variant": "b"}).search("crimson") == [1]
