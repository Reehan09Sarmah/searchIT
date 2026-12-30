import json

import numpy as np
import pandas as pd
from rerank_blanks import JUDGE, LIST, RERANK, all_top10

from searchit.data import gains_by_query, load_labels
from searchit.eval.compare import paired_comparison
from searchit.eval.metrics import mean_skipping_none
from searchit.fill import (
    confusion_counts,
    missing_labels,
    ndcg_scores,
    redraw_gains,
    with_blanks,
)
from searchit.judge import parse_label

PROMPT_HASH, MODEL, EFFORT = "cb8a2607146e", "claude-haiku-5-5", "medium"
REDRAWS, NEEDED, SEED = 1000, 950, 0
DECIDING = [("fine-tuned", "RRF"), ("fine-tuned", "dense")]
PAIRS = [*DECIDING, ("fine-tuned", "ranker v1")]
SHOWN = [*PAIRS, ("untrained", "RRF"), ("untrained", "dense"), ("fine-tuned", "untrained")]
OUT = RERANK / "scores.json"


def answers_from(name):
    rows = [json.loads(line) for line in (JUDGE / name).read_text(encoding="utf-8").splitlines()]
    assert all((r["prompt_hash"], r["model"], r["effort"]) == (PROMPT_HASH, MODEL, EFFORT) for r in rows)
    return {r["id"]: parse_label(r["raw"]) for r in rows}


def judged_blanks():
    key = pd.read_csv(JUDGE / "key.csv")
    old = answers_from("answers_final_v4.jsonl")
    exam, fill = key[key["part"] == "exam"], key[key["part"] == "fill"]
    new, new_answers = pd.read_csv(JUDGE / "key_rerank.csv"), answers_from("answers_rerank_v4.jsonl")
    assert sorted(zip(new["query_id"], new["product_id"])) == list(pd.read_csv(LIST).itertuples(index=False, name=None))
    blanks = [*zip(fill["query_id"], fill["product_id"]), *zip(new["query_id"], new["product_id"])]
    labels = [old[i] or 0 for i in fill["id"]] + [new_answers[i] for i in new["id"]]
    assert len(set(blanks)) == len(blanks) and None not in labels
    table = confusion_counts(exam["label"].astype(int), [old[i] or 0 for i in exam["id"]])
    return blanks, np.array(labels), table


def main():
    if OUT.exists():
        raise SystemExit(f"Already scored once: {OUT}")
    top, human = all_top10(), gains_by_query(load_labels())
    blanks, answers, table = judged_blanks()
    filled = with_blanks(human, blanks, answers)
    missing = missing_labels(top, filled)
    if missing:
        raise SystemExit(f"{len(missing)} top-10 pairs have no label: nothing is scored.")
    scores = {kind: {name: ndcg_scores(ranked, gains) for name, ranked in top.items()}
              for kind, gains in (("original", human), ("filled", filled))}
    means = {kind: {name: mean_skipping_none(s.values()) for name, s in by.items()} for kind, by in scores.items()}
    compared = {kind: {f"{new} minus {old}": paired_comparison(by[old], by[new]) for new, old in SHOWN}
                for kind, by in scores.items()}
    gains, mixes = redraw_gains(top, human, scores["filled"], blanks, answers, table, PAIRS, REDRAWS, SEED)
    redraws = {}
    for (new, old), values in gains.items():
        low, high = np.percentile(values, [2.5, 97.5])
        redraws[f"{new} minus {old}"] = {"mean": float(np.mean(values)), "low": float(low), "high": float(high),
                                         "above": int((np.array(values) > 0).sum())}
    conditions = {}
    for new, old in DECIDING:
        name = f"{new} minus {old}"
        conditions[f"interval above zero, {old}"] = compared["filled"][name]["ci_low"] > 0
        conditions[f"{NEEDED} redraws above zero, {old}"] = redraws[name]["above"] >= NEEDED
    blank_counts = {name: sum(p not in human[q] for q, ids in ranked.items() for p in ids)
                    for name, ranked in top.items()}
    summary = {"means": means, "compared": compared, "redraws": redraws, "conditions": conditions,
               "adopt": all(conditions.values()), "blanks": blank_counts,
               "estimated_mix": np.mean(mixes, axis=0).tolist()}
    OUT.write_text(json.dumps({**summary, "scores": scores, "top10": top}), encoding="utf-8")
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
