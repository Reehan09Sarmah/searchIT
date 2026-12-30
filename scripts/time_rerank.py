import time

import numpy as np
import torch

from searchit.dense import ROOT
from searchit.rerank import load_model, merged_order, read_fold, read_texts, score

EXPORT = ROOT / "data" / "rerank" / "searchit-rerank"
QUERIES, SEED = 30, 0


def main():
    records = [r for number in range(5) for r in read_fold(EXPORT, number)["test"]]
    texts = read_texts(EXPORT)
    tokenizer, model = load_model()
    chosen = np.random.default_rng(SEED).choice(len(records), QUERIES + 1, replace=False)
    seconds = []
    for index in chosen:
        record = records[index]
        start = time.perf_counter()
        scores = score(model, tokenizer, [record], texts)
        merged_order(record["ids"], scores[record["query_id"]])
        seconds.append(time.perf_counter() - start)
    kept = seconds[1:]
    print(f"rerank 50 products on {model.device.type}, {torch.get_num_threads()} threads, {QUERIES} searches: "
          f"median {np.median(kept):.2f} s, fastest {min(kept):.2f} s, slowest {max(kept):.2f} s")


if __name__ == "__main__":
    main()
