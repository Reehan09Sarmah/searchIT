import json

import numpy as np
import pandas as pd
from make_judge_files import top10_by_system, write_jsonl

from searchit.data import gains_by_query, load_labels, load_products, load_queries
from searchit.dense import ROOT
from searchit.judge import blind_records
from searchit.rerank import ORDERS, choose, fingerprint, read_fold

RERANK = ROOT / "data" / "rerank"
EXPORT, RESULTS = RERANK / "searchit-rerank", RERANK / "results"
JUDGE = ROOT / "data" / "judge"
LIST = ROOT / "docs" / "rerank-blanks.csv"
SEED = 0


def check_scores(saved, records):
    assert sorted(saved) == sorted(str(r["query_id"]) for r in records)
    for r in records:
        entry = saved[str(r["query_id"])]
        assert entry["ids"] == r["ids"] and len(entry["scores"]) == 50 and np.isfinite(entry["scores"]).all()


def load_results():
    folds, tested = [], []
    for number in range(5):
        fold = json.loads((RESULTS / f"fold{number}.json").read_text("utf-8"))
        records = read_fold(EXPORT, number)["test"]
        assert fold["fold"] == number and fold["limit"] is None and len(fold["results"]) == 16
        assert choose(fold["results"]) == fold["choice"]
        assert fold["fingerprint"] == fingerprint(EXPORT, number), f"fold {number} was made from other files"
        check_scores(fold["test"], records)
        folds.append(fold)
        tested += records
    assert len({r["query_id"] for r in tested}) == len(tested) == 480
    untrained = json.loads((RESULTS / "untrained.json").read_text("utf-8"))["scores"]
    check_scores(untrained, tested)
    return folds, untrained


def reranked_top10(folds, untrained):
    fine = {
        int(q): ORDERS[fold["choice"]["order"]](e["ids"], e["scores"])[:10]
        for fold in folds for q, e in fold["test"].items()
    }
    raw = {int(q): ORDERS["alone"](e["ids"], e["scores"])[:10] for q, e in untrained.items()}
    return {"untrained": raw, "fine-tuned": fine}


def all_top10():
    return {**top10_by_system(), **reranked_top10(*load_results())}


def main():
    top, gains = all_top10(), gains_by_query(load_labels())
    key = pd.read_csv(JUDGE / "key.csv")
    old = set(map(tuple, key.loc[key["part"] == "fill", ["query_id", "product_id"]].to_numpy()))
    seen = {(q, p) for name in ("untrained", "fine-tuned") for q, ids in top[name].items() for p in ids}
    new = sorted((q, p) for q, p in seen if p not in gains[q] and (q, p) not in old)
    pairs = pd.DataFrame(new, columns=["query_id", "product_id"])
    for name in ("untrained", "fine-tuned"):
        shown = sum((q, p) in set(new) for q, ids in top[name].items() for p in ids)
        print(f"{name}: {shown} new blanks in its top 10s")
    print(f"{len(pairs)} new blank pairs to judge, {pairs['query_id'].nunique()} searches")
    queries = load_queries()
    text = dict(zip(queries["query_id"], queries["query"], strict=True))
    blind, key = blind_records(pairs, text, load_products(), SEED)
    pairs.to_csv(LIST, index=False)
    write_jsonl(JUDGE / "blind_rerank.jsonl", blind)
    key[["id", "query_id", "product_id"]].to_csv(JUDGE / "key_rerank.csv", index=False)


if __name__ == "__main__":
    main()
