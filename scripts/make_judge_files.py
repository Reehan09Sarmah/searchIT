import json
import shutil

import lightgbm as lgb
import pandas as pd

from searchit.data import gains_by_query, load_labels, load_products, load_queries
from searchit.dense import ROOT
from searchit.features import FEATURES, load_features
from searchit.judge import GUIDELINE_QUERIES, blind_records, split_sample
from searchit.ranker import ranked_ids

SEED = 0
OUT = ROOT / "data" / "judge"
PROMPT = ROOT / "configs" / "judge_prompt.txt"
BACKUP = ROOT.parent / "searchit-judge-backup"


def top10_by_system():
    table = load_features()
    run = json.loads((ROOT / "data" / "ranker" / "run.json").read_text(encoding="utf-8"))
    models = {}
    for fold in run["folds"]:
        model = lgb.Booster(model_file=str(ROOT / "data" / "ranker" / f"fold{fold['fold']}_{fold['chosen']}.txt"))
        models.update(dict.fromkeys(fold["test_ids"], model))
    top = {"BM25": {}, "dense": {}, "RRF": {}, "ranker v1": {}}
    for query_id, rows in table.groupby("query_id"):
        for name, column in (("BM25", "bm25_rank"), ("dense", "dense_rank")):
            top[name][query_id] = rows[rows[column] <= 10].sort_values(column)["product_id"].tolist()
        top["RRF"][query_id] = rows.sort_values("rrf_position")["product_id"].head(10).tolist()
        top["ranker v1"][query_id] = ranked_ids(rows, models[query_id].predict(rows[FEATURES]))[:10]
    return top


def top10_pool():
    top = top10_by_system()
    pairs = [(q, p) for q in top["RRF"] for p in sorted({p for ranked in top.values() for p in ranked[q]})]
    return pd.DataFrame(pairs, columns=["query_id", "product_id"])


def write_jsonl(path, records):
    path.write_text("".join(json.dumps(r) + "\n" for r in records), encoding="utf-8")


def main():
    gains = gains_by_query(load_labels())
    queries = load_queries()
    text = dict(zip(queries["query_id"], queries["query"], strict=True))
    pool = top10_pool()
    pool["label"] = [gains[q].get(p) for q, p in zip(pool["query_id"], pool["product_id"], strict=True)]
    pool["query"] = pool["query_id"].map(text)
    unlabeled = pool[pool["label"].isna()]
    practice, exam = split_sample(pool.dropna(subset=["label"]), GUIDELINE_QUERIES, SEED)
    pairs = pd.concat([unlabeled.assign(part="fill"), practice.assign(part="practice"), exam.assign(part="exam")])
    blind, key = blind_records(pairs, text, load_products(), SEED)
    practice_ids = set(key[key["part"] == "practice"]["id"])

    upload = OUT / "upload"
    upload.mkdir(parents=True, exist_ok=True)
    write_jsonl(upload / "blind.jsonl", blind)
    (upload / "practice_ids.txt").write_text("\n".join(sorted(practice_ids)), encoding="utf-8")
    shutil.copy(PROMPT, upload / PROMPT.name)
    key[["id", "query_id", "product_id", "label", "part"]].to_csv(OUT / "key.csv", index=False)

    BACKUP.mkdir(exist_ok=True)
    write_jsonl(BACKUP / "blind_practice.jsonl", [r for r in blind if r["id"] in practice_ids])
    shutil.copy(PROMPT, BACKUP / "guidelines.txt")

    print(f"pool {len(pool):,} pairs; unlabeled {len(unlabeled):,} from {unlabeled['query_id'].nunique()} queries")
    print(f"blind file {len(blind):,} pairs (practice {len(practice)}, exam {len(exam)})")
    print(f"upload to Colab: {upload}\nkey (never upload): {OUT / 'key.csv'}\nbackup folder: {BACKUP}")


if __name__ == "__main__":
    main()
