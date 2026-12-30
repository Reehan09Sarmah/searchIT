import argparse
import json

import pandas as pd

from searchit.dense import ROOT
from searchit.judge import linear_weighted_kappa, parse_label

NAMES = {0: "Irrelevant", 1: "Partial", 2: "Exact"}


def main():
    parser = argparse.ArgumentParser(description="Score a judge against the human labels.")
    parser.add_argument("answers", help="answers .jsonl with one {id, raw} per line")
    parser.add_argument("--prompt-hash", help="which prompt version to score (default: the last one in the file)")
    parser.add_argument("--part", choices=["practice", "check", "exam"], default="practice")
    args = parser.parse_args()
    key = pd.read_csv(ROOT / "data" / "judge" / ("key_check.csv" if args.part == "check" else "key.csv"))
    key = key[key["part"] == args.part]
    with open(args.answers, encoding="utf-8") as file:
        lines = [json.loads(line) for line in file if line.strip()]
    version = args.prompt_hash or lines[-1].get("prompt_hash")
    raw = {r["id"]: r["raw"] for r in lines if r.get("prompt_hash") == version}
    missing = key[~key["id"].isin(raw)]
    if len(missing):
        raise SystemExit(f"{len(missing)} of {len(key)} {args.part} pairs have no answer for prompt version {version}")
    parsed = [parse_label(raw[i]) for i in key["id"]]
    judge = [0 if label is None else label for label in parsed]
    human = key["label"].astype(int).tolist()

    print(f"prompt version {version}; unreadable answers: {parsed.count(None)} (counted as Irrelevant)")
    print(f"linear weighted kappa: {linear_weighted_kappa(human, judge):.3f}   ({'needs at least 0.6' if args.part == 'exam' else 'the 0.6 bar applies to the exam, not here'})")
    print(f"same answer: {sum(h == j for h, j in zip(human, judge, strict=True))} of {len(human)}")
    print(f"mean of (judge minus human): {sum(j - h for h, j in zip(human, judge, strict=True)) / len(human):+.3f}")
    table = pd.crosstab(pd.Series(human, name="human").map(NAMES), pd.Series(judge, name="judge").map(NAMES))
    print(table.to_string())


if __name__ == "__main__":
    main()
