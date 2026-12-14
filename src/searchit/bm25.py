import re
from collections import Counter, defaultdict
from math import log

import numpy as np

from searchit.config import load_config

SELECTED_FEATURES = {"color", "material", "primarymaterial", "style", "finish", "producttype"}
NAME_REPEATS = 3


def tokenize(text):
    if not isinstance(text, str):
        return []
    return re.findall(r"[a-z0-9]+", text.lower())


def feature_values(features, names=SELECTED_FEATURES):
    tokens = []
    for part in str(features).split("|") if isinstance(features, str) else []:
        name, sep, value = part.partition(":")
        if sep and name.strip().lower() in names:
            tokens += tokenize(value)
    return tokens


def product_text(row, with_features=False):
    tokens = tokenize(row["product_name"]) * NAME_REPEATS
    for field in ("product_class", "category hierarchy", "product_description"):
        tokens += tokenize(row[field])
    if with_features:
        tokens += feature_values(row["product_features"])
    return tokens


class BM25Index:
    def __init__(self, ids, docs, k1=1.5, b=0.75):
        self.ids = np.asarray(ids)
        self.k1, self.b = k1, b
        self.lengths = np.array([len(doc) for doc in docs], dtype=float)
        self.avglen = self.lengths.mean()
        postings = defaultdict(lambda: ([], []))
        for doc_index, doc in enumerate(docs):
            for term, tf in Counter(doc).items():
                postings[term][0].append(doc_index)
                postings[term][1].append(tf)
        self.postings = {t: (np.array(d), np.array(f, dtype=float)) for t, (d, f) in postings.items()}

    def scores(self, query_tokens):
        total = len(self.ids)
        result = np.zeros(total)
        for term in set(query_tokens):
            if term not in self.postings:
                continue
            docs, tf = self.postings[term]
            idf = log(1 + (total - len(docs) + 0.5) / (len(docs) + 0.5))
            norm = 1 - self.b + self.b * self.lengths[docs] / self.avglen
            result[docs] += idf * tf * (self.k1 + 1) / (tf + self.k1 * norm)
        return result

    def search(self, query, k=500):
        scores = self.scores(tokenize(query))
        top = np.argsort(-scores, kind="stable")[:k]
        return [int(pid) for pid in self.ids[top[scores[top] > 0]]]


def build_index(products, config=None):
    config = config or load_config("bm25")
    with_features = {"a": False, "b": True}[config["variant"]]
    docs = [product_text(row, with_features) for _, row in products.iterrows()]
    return BM25Index(products["product_id"], docs, config["k1"], config["b"])
