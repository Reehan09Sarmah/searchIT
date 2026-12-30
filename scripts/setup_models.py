import json
import zipfile

import torch

from searchit.rerank import read_fold, read_texts, score
from searchit.serve import EXPORT, RESULTS, load_fold_model

FILES = ("config.json", "model.safetensors", "tokenizer.json", "tokenizer_config.json")
SEARCHES, TOLERANCE = 5, 0.05


def unzip(number):
    folder = RESULTS / f"fold{number}_model"
    if all((folder / name).exists() for name in FILES):
        return
    (source,) = RESULTS.glob(f"fold{number}_model-*.zip")
    folder.mkdir(exist_ok=True)
    with zipfile.ZipFile(source) as archive:
        for name in FILES:
            (folder / name).write_bytes(archive.read(f"fold{number}_model/{name}"))


def largest_gap(number):
    saved = json.loads((RESULTS / f"fold{number}.json").read_text("utf-8"))["valid"]
    records = read_fold(EXPORT, number)["valid"][:SEARCHES]
    tokenizer, model = load_fold_model(number)
    scores = score(model, tokenizer, records, read_texts(EXPORT))
    assert all(saved[str(q)]["ids"] == r["ids"] for r, q in zip(records, scores, strict=True))
    return max((torch.tensor(values) - torch.tensor(saved[str(q)]["scores"])).abs().max().item()
               for q, values in scores.items())


def main():
    gaps = []
    for number in range(5):
        unzip(number)
        gaps.append(largest_gap(number))
        print(f"fold {number}: loads; largest score difference on {SEARCHES} validation searches {gaps[-1]:.4f}")
    if max(gaps) > TOLERANCE:
        raise SystemExit(f"STOP: a model does not match its saved scores (tolerance {TOLERANCE})")
    print("all five models match")


if __name__ == "__main__":
    main()
