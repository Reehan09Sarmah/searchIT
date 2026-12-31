import argparse
import json

import pandas as pd
from make_judge_files import write_jsonl
from score_rerank import answers_from, judged_blanks

from searchit.data import gains_by_query, load_labels, load_products, load_queries
from searchit.dense import ROOT
from searchit.eval.compare import paired_comparison
from searchit.eval.metrics import mean_skipping_none
from searchit.fill import missing_labels, ndcg_scores, with_blanks
from searchit.judge import blind_records
from searchit.rerank import order_by_score, read_fold, read_texts
from searchit.serve import EXPORT, RESULTS, SHIPPED_FOLD, load_searcher, rerank_ids

JUDGE = ROOT / "data" / "judge"
LIST = ROOT / "docs" / "serving-blanks.csv"
TOP = EXPORT.parent / "fold1_top10.json"
OUT = EXPORT.parent / "fold1_scores.json"
SHOWN = [("slow", "RRF"), ("fast", "RRF"), ("fast", "slow")]


def top10():
    searcher = load_searcher()
    queries, products = read_texts(EXPORT)
    saved = json.loads((RESULTS / f"fold{SHIPPED_FOLD}.json").read_text("utf-8"))["test"]
    top = {"RRF": {}, "slow": {}, "fast": {}}
    for r in read_fold(EXPORT, SHIPPED_FOLD)["test"]:
        q, ids, query = r["query_id"], r["ids"], queries[str(r["query_id"])]
        assert searcher.candidates(query, {}) == ids, f"live RRF list differs from the tested one: {query}"
        documents = [products[str(p)] for p in ids]
        ranked, _ = rerank_ids(searcher.scorer, query, ids, documents, searcher.settings["tokens"], searcher.settings["products"])
        assert [f["product_id"] for f in searcher.search(query)[0]] == ranked[:10], f"search() differs: {query}"
        top["RRF"][q], top["fast"][q] = ids[:10], ranked[:10]
        top["slow"][q] = order_by_score(ids, saved[str(q)]["scores"])[:10]
    return top


def find_blanks():
    if LIST.exists():
        raise SystemExit(f"Already listed: {LIST}")
    top, human = top10(), gains_by_query(load_labels())
    judged = set(judged_blanks()[0])
    new = sorted({(q, p) for q, ids in top["fast"].items() for p in ids if p not in human[q] and (q, p) not in judged})
    pairs = pd.DataFrame(new, columns=["query_id", "product_id"])
    pairs.to_csv(LIST, index=False)
    TOP.write_text(json.dumps(top), encoding="utf-8")
    if new:
        queries = load_queries()
        blind, key = blind_records(pairs, dict(zip(queries["query_id"], queries["query"])), load_products(), 0)
        write_jsonl(JUDGE / "blind_serving.jsonl", blind)
        key[["id", "query_id", "product_id"]].to_csv(JUDGE / "key_serving.csv", index=False)
    print(f"96 searches: live lists match the tested ones; {len(new)} new blanks to judge")


def all_filled(human):
    blanks, answers, _ = judged_blanks()
    labels = [int(a) for a in answers]
    if len(pd.read_csv(LIST)):
        key, new = pd.read_csv(JUDGE / "key_serving.csv"), answers_from("answers_serving_v4.jsonl")
        blanks += list(zip(key["query_id"], key["product_id"]))
        labels += [new[i] for i in key["id"]]
    assert None not in labels
    return with_blanks(human, blanks, labels)


def score():
    if OUT.exists():
        raise SystemExit(f"Already scored once: {OUT}")
    top = {name: {int(q): ids for q, ids in ranked.items()} for name, ranked in json.loads(TOP.read_text("utf-8")).items()}
    human = gains_by_query(load_labels())
    filled = all_filled(human)
    assert not missing_labels(top, filled), "a top-10 pair has no label"
    summary = {}
    for kind, gains in (("original", human), ("filled", filled)):
        scores = {name: ndcg_scores(ranked, gains) for name, ranked in top.items()}
        summary[kind] = {
            "means": {name: mean_skipping_none(s.values()) for name, s in scores.items()},
            "compared": {f"{new} minus {old}": paired_comparison(scores[old], scores[new]) for new, old in SHOWN},
        }
    OUT.write_text(json.dumps(summary), encoding="utf-8")
    for kind, s in summary.items():
        print(kind, "  ".join(f"{n} {v:.3f}" for n, v in s["means"].items()))
        for name, r in s["compared"].items():
            print(f"  {name}: {r['mean_diff']:+.4f} [{r['ci_low']:+.4f}, {r['ci_high']:+.4f}] ({r['n']} searches)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("step", choices=["blanks", "score"])
    {"blanks": find_blanks, "score": score}[parser.parse_args().step]()
