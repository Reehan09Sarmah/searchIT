import argparse
import hashlib
import json
import math

import numpy as np

from searchit.claude_judge import ask_claude, build_message, read_answers
from searchit.dense import ROOT

MODEL, EFFORT, BATCH = "claude-haiku-5-5", "medium", 100
PROMPTS = {"v4": ROOT / "configs" / "judge_prompt.txt", "v5": ROOT / "configs" / "judge_prompt_claude.txt"}
JUDGE = ROOT / "data" / "judge"
EMPTY_FOLDER = ROOT.parent / "searchit-judge-backup"


def load_pairs(part):
    if part in ("check", "rerank", "serving"):
        return [json.loads(line) for line in (JUDGE / f"blind_{part}.jsonl").read_text(encoding="utf-8").splitlines()]
    practice = set((JUDGE / "upload" / "practice_ids.txt").read_text().split())
    rows = [json.loads(line) for line in (JUDGE / "upload" / "blind.jsonl").read_text(encoding="utf-8").splitlines()]
    return [r for r in rows if r["id"] not in practice]


def main():
    parser = argparse.ArgumentParser(description="Judge pairs with Claude Haiku in shuffled batches.")
    parser.add_argument("part", choices=["check", "final", "rerank", "serving"], help="final = exam mixed with unlabeled pairs; rerank, serving = new blanks")
    parser.add_argument("--prompt", choices=PROMPTS, required=True)
    args = parser.parse_args()
    if args.part in ("rerank", "serving") and args.prompt != "v4":
        raise SystemExit("New blanks are judged with the frozen prompt v4 only.")
    out = JUDGE / f"answers_{args.part}_{args.prompt}.jsonl"
    if args.part == "final" and any(path != out for path in JUDGE.glob("answers_final_*.jsonl")):
        raise SystemExit("The exam was already started with another prompt. It can only be taken once.")
    prompt = PROMPTS[args.prompt].read_text(encoding="utf-8")
    version = hashlib.sha256(prompt.encode()).hexdigest()[:12]
    saved = [json.loads(line) for line in out.read_text(encoding="utf-8").splitlines()] if out.exists() else []
    if any(row["prompt_hash"] != version for row in saved):
        raise SystemExit(f"{out.name} was made with another version of this prompt.")
    done = {row["id"] for row in saved}
    pairs = load_pairs(args.part)
    todo = [r for r in pairs if r["id"] not in done]
    print(f"prompt {args.prompt} ({version}), {MODEL}: {len(done)} already answered, {len(todo)} to do")
    batches = np.array_split(np.array(todo, dtype=object), math.ceil(len(todo) / BATCH)) if todo else []
    for number, batch in enumerate(batches, start=1):
        message = build_message(prompt, "\n".join(json.dumps(r) for r in batch))
        answers = read_answers(ask_claude(message, MODEL, EFFORT, EMPTY_FOLDER), {r["id"] for r in batch})
        with out.open("a", encoding="utf-8") as file:
            for pair_id, raw in answers.items():
                file.write(json.dumps({"id": pair_id, "raw": raw, "prompt_hash": version, "model": MODEL, "effort": EFFORT}) + "\n")
        done |= set(answers)
        print(f"message {number} of {len(batches)}: {len(answers)} of {len(batch)} answers saved", flush=True)
    print(f"{len(done)} of {len(pairs)} pairs answered, saved to {out}")
    if len(done) < len(pairs):
        print("Some pairs are missing. Run the same command again to ask only for those.")


if __name__ == "__main__":
    main()
