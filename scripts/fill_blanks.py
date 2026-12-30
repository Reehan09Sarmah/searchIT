import json

import numpy as np
import pandas as pd
from make_judge_files import OUT, top10_by_system

from searchit.data import gains_by_query, load_labels
from searchit.eval.compare import paired_comparison
from searchit.eval.metrics import mean_skipping_none
from searchit.fill import confusion_counts, ndcg_scores, redraw_labels, with_blanks
from searchit.judge import linear_weighted_kappa, parse_label

BAR, REDRAWS, NEEDED, SEED = 0.6, 1000, 950, 0
NAMES = ["Irrelevant", "Partial", "Exact"]


def compare(top, gains):
    scores = {name: ndcg_scores(ranked, gains) for name, ranked in top.items()}
    return scores, paired_comparison(scores["RRF"], scores["ranker v1"])


def line(label, scores, gain):
    means = "  ".join(f"{name} {mean_skipping_none(s.values()):.3f}" for name, s in scores.items())
    print(f"{label:18s} {means}  | v1 minus RRF {gain['mean_diff']:+.4f} "
          f"[{gain['ci_low']:+.4f}, {gain['ci_high']:+.4f}]  ({gain['n']} queries)", flush=True)


def main():
    key = pd.read_csv(OUT / "key.csv")
    lines = (OUT / "answers_final_v4.jsonl").read_text(encoding="utf-8").splitlines()
    raw = {row["id"]: row["raw"] for row in map(json.loads, lines)}
    key = key[key["part"] != "practice"].copy()
    key["judge"] = [parse_label(raw[i]) or 0 for i in key["id"]]
    exam, fill = key[key["part"] == "exam"], key[key["part"] == "fill"]
    kappa = linear_weighted_kappa(exam["label"], exam["judge"])
    print(f"exam kappa {kappa:.3f}")
    if kappa < BAR:
        raise SystemExit("The judge failed the exam: nothing is filled.")

    human, top = gains_by_query(load_labels()), top10_by_system()
    blanks = list(zip(fill["query_id"], fill["product_id"], strict=True))
    answers = fill["judge"].to_numpy()
    for label, value in (("blanks as 0", 0), ("blanks as Partial", 1), ("blanks as Exact", 2)):
        line(label, *compare(top, with_blanks(human, blanks, np.full(len(blanks), value))))
    scores, gain = compare(top, with_blanks(human, blanks, answers))
    line("filled by judge", scores, gain)

    judged = dict(zip(blanks, answers, strict=True))
    for name in ("RRF", "ranker v1"):
        shown = [judged[q, p] for q, ids in top[name].items() for p in ids if (q, p) in judged]
        print(f"{name}: {len(shown)} blanks, judged " + ", ".join(f"{NAMES[g]} {shown.count(g)}" for g in (2, 1, 0)))

    rng, table = np.random.default_rng(SEED), confusion_counts(exam["label"].astype(int), exam["judge"])
    touched = set(fill["query_id"])
    part = {name: {q: ids for q, ids in top[name].items() if q in touched} for name in ("RRF", "ranker v1")}
    whole = with_blanks(human, blanks, answers)
    fixed = [v - r for q in top["RRF"] if q not in touched
             for r, v in [(ndcg_scores({q: top["RRF"][q]}, whole)[q], ndcg_scores({q: top["ranker v1"][q]}, whole)[q])]
             if r is not None]
    gains, mixes = [], []
    for _ in range(REDRAWS):
        labels, mix = redraw_labels(table, answers, rng)
        filled = with_blanks({q: human.get(q, {}) for q in touched}, blanks, labels)
        rrf, v1 = ndcg_scores(part["RRF"], filled), ndcg_scores(part["ranker v1"], filled)
        gains.append(np.mean(fixed + [v1[q] - rrf[q] for q in touched if rrf[q] is not None]))
        mixes.append(mix)
    gains = np.array(gains)
    low, high = np.percentile(gains, [2.5, 97.5])
    above = int((gains > 0).sum())
    print("judge's answers on the blanks: " + ", ".join(f"{NAMES[g]} {(answers == g).mean():.0%}" for g in (2, 1, 0)))
    print("estimated true mix:            " + ", ".join(f"{NAMES[g]} {np.mean(mixes, axis=0)[g]:.0%}" for g in (2, 1, 0)))
    print(f"{REDRAWS} redraws: mean {gains.mean():+.4f}, range [{low:+.4f}, {high:+.4f}], {above} above zero")
    print("CONFIRMED" if gain["ci_low"] > 0 and above >= NEEDED else "UNPROVEN")


if __name__ == "__main__":
    main()
