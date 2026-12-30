import json
import shutil
from pathlib import Path

from searchit.config import load_config
from searchit.data import gains_by_query, load_labels, load_products, load_queries
from searchit.dense import ROOT, dense_text
from searchit.eval.split import query_folds
from searchit.features import load_features
from searchit.ranker import inner_split
from searchit.rerank import split_records

OUT = ROOT / "data" / "rerank" / "searchit-rerank"
TOP = 50


def write_jsonl(path, records):
    path.write_text("".join(json.dumps(r) + "\n" for r in records), encoding="utf-8")


def rrf_top():
    table = load_features()
    table = table[table["rrf_position"] <= TOP].sort_values(["query_id", "rrf_position"])
    return {int(q): rows["product_id"].astype(int).tolist() for q, rows in table.groupby("query_id")}


def main():
    top, gains = rrf_top(), gains_by_query(load_labels())
    pairs = sum(map(len, top.values()))
    labeled = sum(p in gains[q] for q, ids in top.items() for p in ids)
    assert (len(top), pairs, labeled) == (480, 24000, 19631), (len(top), pairs, labeled)

    folds = query_folds(sorted(gains))
    ranker = json.loads((ROOT / "data" / "ranker" / "run.json").read_text(encoding="utf-8"))
    assert [sorted(test) for _, test in folds] == [sorted(f["test_ids"]) for f in ranker["folds"]]

    OUT.mkdir(parents=True, exist_ok=True)
    for number, (train_ids, test_ids) in enumerate(folds):
        fit_ids, valid_ids = inner_split(train_ids, seed=number)
        parts = split_records(top, gains, fit_ids, valid_ids, test_ids)
        for part, records in parts.items():
            write_jsonl(OUT / f"fold{number}_{part}.jsonl", records)
        print(f"fold {number}: {len(parts['train'])} train queries "
              f"({sum(len(r['ids']) for r in parts['train']):,} labeled pairs), "
              f"{len(parts['valid'])} validation, {len(parts['test'])} test")

    queries, words = load_queries(), load_config("dense")["description_words"]
    wanted = {p for ids in top.values() for p in ids}
    products = load_products()
    texts = {int(r["product_id"]): dense_text(r, words) for _, r in products[products["product_id"].isin(wanted)].iterrows()}
    (OUT / "queries.json").write_text(json.dumps(dict(zip(map(int, queries["query_id"]), queries["query"]))), encoding="utf-8")
    (OUT / "products.json").write_text(json.dumps(texts), encoding="utf-8")
    for source in ("rerank.py", "eval/metrics.py"):
        shutil.copy(ROOT / "src" / "searchit" / source, OUT / Path(source).name)

    files = sorted(OUT.iterdir())
    size = sum(f.stat().st_size for f in files) / 1e6
    print(f"{pairs:,} pairs, {labeled:,} labeled, {len(texts):,} products\n{len(files)} files, {size:.0f} MB, in {OUT}")


if __name__ == "__main__":
    main()
