from pathlib import Path

import pandas as pd

RAW_DIR = Path(__file__).resolve().parents[2] / "data" / "raw"
GAINS = {"Exact": 2, "Partial": 1, "Irrelevant": 0}


def _read(name, raw_dir):
    return pd.read_csv(Path(raw_dir) / name, sep="\t")


def load_products(raw_dir=RAW_DIR):
    return _read("product.csv", raw_dir)


def load_queries(raw_dir=RAW_DIR):
    return _read("query.csv", raw_dir)


def load_labels(raw_dir=RAW_DIR):
    labels = _read("label.csv", raw_dir)
    labels["gain"] = labels["label"].map(GAINS)
    labels = labels.sort_values("gain", ascending=False)
    return labels.drop_duplicates(["query_id", "product_id"]).sort_values("id").reset_index(drop=True)


def gains_by_query(labels):
    return {
        int(qid): dict(zip(group["product_id"].astype(int), group["gain"].astype(int)))
        for qid, group in labels.groupby("query_id")
    }
