import json
import random
import re

import numpy as np
import pandas as pd

GAIN = {"irrelevant": 0, "partial": 1, "exact": 2}
BLIND_FIELDS = ("id", "query", "name", "class", "description")
DESCRIPTION_WORDS = 200
PRACTICE = {2: 34, 1: 33, 0: 33}
EXAM = {2: 66, 1: 67, 0: 67}
GUIDELINE_QUERIES = {
    "wicker outdoor bar", "chair and a half recliner", "shamrock", "farmhouse cabinet",
    "wire basket with dividers", "kids chair", "48 in entry table with side by side drawer",
    "salon chair",
}


def linear_weighted_kappa(human, judge):
    human, judge = np.asarray(human), np.asarray(judge)
    observed = np.abs(human - judge).mean()
    by_luck = np.abs(human[:, None] - judge[None, :]).mean()
    return float(1 - observed / by_luck)


def parse_label(text):
    found = re.search(r"\{[^{}]*\}", text)
    if not found:
        return None
    try:
        label = json.loads(found.group())["label"]
    except (ValueError, KeyError):
        return None
    return GAIN.get(str(label).strip().lower())


def _balanced(pool, sizes, seed):
    return pd.concat(pool[pool["label"] == label].sample(size, random_state=seed) for label, size in sizes.items())


def split_sample(pool, excluded, seed):
    pool = pool[~pool["query"].isin(excluded)].sort_values(["query_id", "product_id"])
    practice = _balanced(pool, PRACTICE, seed)
    exam = _balanced(pool[~pool["query_id"].isin(practice["query_id"])], EXAM, seed)
    return practice, exam


def _text(value, words=None):
    return "" if pd.isna(value) else " ".join(str(value).split()[:words])


def blind_records(pairs, query_text, products, seed):
    info = products.set_index("product_id")
    order = list(range(len(pairs)))
    random.Random(seed).shuffle(order)
    pairs = pairs.iloc[order].reset_index(drop=True)
    pairs.insert(0, "id", [f"p{number:05d}" for number in range(len(pairs))])
    blind = [
        {
            "id": row.id, "query": query_text[row.query_id],
            "name": _text(info.at[row.product_id, "product_name"]),
            "class": _text(info.at[row.product_id, "product_class"]),
            "description": _text(info.at[row.product_id, "product_description"], DESCRIPTION_WORDS),
        }
        for row in pairs.itertuples()
    ]
    return blind, pairs
