import random

import pandas as pd
from make_judge_files import OUT, SEED, write_jsonl

from searchit.data import gains_by_query, load_labels, load_products, load_queries
from searchit.features import load_features
from searchit.judge import GUIDELINE_QUERIES, blind_records

PER_LABEL = 60
DEPTH = 50


def main():
    gains = gains_by_query(load_labels())
    queries = load_queries()
    text = dict(zip(queries["query_id"], queries["query"], strict=True))
    key = pd.read_csv(OUT / "key.csv")
    used = set(key[key["part"].isin(["practice", "exam"])]["query_id"])
    free = sorted(q for q in text if q not in used and text[q] not in GUIDELINE_QUERIES)
    random.Random(SEED).shuffle(free)
    check_queries, study_queries = free[: len(free) // 2], free[len(free) // 2 :]

    table = load_features()
    pool = table[table["rrf_position"] <= DEPTH][["query_id", "product_id"]].copy()
    pool["label"] = [gains[q].get(p) for q, p in zip(pool["query_id"], pool["product_id"], strict=True)]
    pool = pool[pool["query_id"].isin(check_queries)].dropna(subset=["label"])
    print("available by label:", pool["label"].value_counts().to_dict())
    pairs = pd.concat(pool[pool["label"] == g].sample(PER_LABEL, random_state=SEED) for g in (2, 1, 0))
    blind, check = blind_records(pairs, text, load_products(), SEED + 1)
    for record in blind:
        record["id"] = record["id"].replace("p", "c")
    check["id"] = check["id"].str.replace("p", "c")
    write_jsonl(OUT / "blind_check.jsonl", blind)
    check.assign(part="check")[["id", "query_id", "product_id", "label", "part"]].to_csv(OUT / "key_check.csv", index=False)
    pd.Series(study_queries, name="query_id").to_csv(OUT / "study_queries.csv", index=False)
    print(f"{len(check)} check pairs from {check['query_id'].nunique()} queries; {len(study_queries)} study queries")


if __name__ == "__main__":
    main()
