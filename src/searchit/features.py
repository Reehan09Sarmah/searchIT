import pandas as pd

from searchit.bm25 import build_index, product_text, tokenize
from searchit.config import load_config
from searchit.data import gains_by_query, load_labels, load_products, load_queries
from searchit.dense import (
    ROOT,
    DenseIndex,
    DenseRetriever,
    load_model,
    load_vectors,
    vectors_path,
)
from searchit.hybrid import fuse

FEATURE_GROUPS = {
    "bm25": ["bm25_score", "bm25_rel", "bm25_rank"],
    "dense": ["dense_score", "dense_gap", "dense_rank"],
    "rrf": ["rrf_position", "rrf_score"],
    "ratings": ["rating_count", "average_rating"],
    "overlap": ["name_overlap", "text_overlap", "phrase_in_name"],
}
FEATURES = [name for group in FEATURE_GROUPS.values() for name in group]
KEY_COLUMNS = ["query_id", "product_id", "label", "judged"]
FEATURES_PATH = ROOT / "data" / "features" / "shortlist.csv"
FEATURE_GROUPS_V2 = {**FEATURE_GROUPS, "overlap": [*FEATURE_GROUPS["overlap"], "query_length"]}
FEATURES_V2 = [name for group in FEATURE_GROUPS_V2.values() for name in group]
FEATURES_V2_PATH = ROOT / "data" / "features" / "shortlist_v2.csv"
STOP_WORDS = frozenset([
    "a", "an", "and", "the", "of", "for", "to", "in", "on",
    "with", "at", "by", "from", "is", "are", "that", "or",
])
SHORTLIST = 500
NOT_IN_LIST = 1001


def rank_map(ranked):
    return {product_id: rank for rank, product_id in enumerate(ranked, start=1)}


def rrf_score(rank_bm25, rank_dense, k, dense_weight):
    parts = ((1.0, rank_bm25), (dense_weight, rank_dense))
    return sum(weight / (k + rank) for weight, rank in parts if rank is not None)


def overlap_features(query_tokens, name_tokens, text_tokens):
    wanted = set(query_tokens)
    if not wanted:
        return 0.0, 0.0, 0.0
    phrase = " ".join(query_tokens) in " ".join(name_tokens)
    return len(wanted & set(name_tokens)) / len(wanted), len(wanted & text_tokens) / len(wanted), float(phrase)


def content_words(tokens):
    return [token for token in tokens if token not in STOP_WORDS]


def overlap_features_v2(query_tokens, name_tokens, text_tokens):
    return overlap_features(
        content_words(query_tokens), content_words(name_tokens), set(text_tokens) - STOP_WORDS
    )


def add_v2_features(table, products, queries):
    query_tokens = {q: tokenize(t) for q, t in zip(queries["query_id"], queries["query"], strict=True)}
    wanted = products[products["product_id"].isin(table["product_id"])]
    tokens = {
        row["product_id"]: (tokenize(row["product_name"]), set(product_text(row, True)))
        for _, row in wanted.iterrows()
    }
    overlaps = [
        overlap_features_v2(query_tokens[q], *tokens[p])
        for q, p in zip(table["query_id"], table["product_id"], strict=True)
    ]
    new = table.copy()
    new[FEATURE_GROUPS["overlap"]] = overlaps
    new["query_length"] = [len(content_words(query_tokens[q])) for q in table["query_id"]]
    return new


class FeatureBuilder:
    def __init__(self, products, bm25, retriever, vector_ids, vectors, hybrid_config):
        self.bm25, self.retriever, self.vectors, self.config = bm25, retriever, vectors, hybrid_config
        self.bm25_row = {int(p): i for i, p in enumerate(bm25.ids)}
        self.vector_row = {int(p): i for i, p in enumerate(vector_ids)}
        rows = [row for _, row in products.iterrows()]
        ids = [int(row["product_id"]) for row in rows]
        self.name_tokens = {i: tokenize(row["product_name"]) for i, row in zip(ids, rows, strict=True)}
        self.text_tokens = {i: set(product_text(row, True)) for i, row in zip(ids, rows, strict=True)}
        self.ratings = {i: (row["rating_count"], row["average_rating"]) for i, row in zip(ids, rows, strict=True)}

    def rows(self, query_id, query, gains):
        depth, k, weight = self.config["depth"], self.config["k"], self.config["dense_weight"]
        bm25_scores = self.bm25.scores(tokenize(query))
        query_vector = self.retriever.encode_query(query)
        dense_scores = self.vectors @ query_vector
        bm25_ranks = rank_map(self.bm25.search(query, depth))
        dense_ranks = rank_map(self.retriever.index.search(query_vector, depth))
        shortlist = fuse(list(bm25_ranks), list(dense_ranks), k, weight, depth)[:SHORTLIST]
        best_bm25, best_dense = bm25_scores.max(), dense_scores.max()
        query_tokens = tokenize(query)
        records = []
        for position, product_id in enumerate(shortlist, start=1):
            bm25_score = bm25_scores[self.bm25_row[product_id]]
            dense_score = dense_scores[self.vector_row[product_id]]
            name_overlap, text_overlap, phrase = overlap_features(
                query_tokens, self.name_tokens[product_id], self.text_tokens[product_id]
            )
            rating_count, average_rating = self.ratings[product_id]
            records.append({
                "query_id": query_id, "product_id": product_id,
                "label": gains.get(product_id, 0), "judged": product_id in gains,
                "bm25_score": bm25_score, "bm25_rel": bm25_score / best_bm25 if best_bm25 else 0.0,
                "bm25_rank": bm25_ranks.get(product_id, NOT_IN_LIST),
                "dense_score": dense_score, "dense_gap": best_dense - dense_score,
                "dense_rank": dense_ranks.get(product_id, NOT_IN_LIST),
                "rrf_position": position,
                "rrf_score": rrf_score(bm25_ranks.get(product_id), dense_ranks.get(product_id), k, weight),
                "rating_count": rating_count, "average_rating": average_rating,
                "name_overlap": name_overlap, "text_overlap": text_overlap, "phrase_in_name": phrase,
            })
        return records


def build_features_table(progress=lambda items: items):
    products, queries = load_products(), load_queries()
    gains = gains_by_query(load_labels())
    dense_config, hybrid_config = load_config("dense"), load_config("hybrid")
    vector_ids, vectors = load_vectors(vectors_path(dense_config["model"], dense_config["description_words"]))
    retriever = DenseRetriever(
        load_model(dense_config["model"], dense_config["max_seq_length"]),
        DenseIndex(vector_ids, vectors), dense_config["query_prefix"],
    )
    builder = FeatureBuilder(products, build_index(products), retriever, vector_ids, vectors, hybrid_config)
    texts = dict(zip(queries["query_id"], queries["query"], strict=True))
    records = []
    for query_id in progress(sorted(gains)):
        records += builder.rows(query_id, texts[query_id], gains[query_id])
    return pd.DataFrame.from_records(records, columns=KEY_COLUMNS + FEATURES)


def load_features(path=FEATURES_PATH):
    return pd.read_csv(path)


def save_features(table, path=FEATURES_PATH):
    path.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(path, index=False)
