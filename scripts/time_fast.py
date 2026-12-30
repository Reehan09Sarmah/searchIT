import json
import time

import numpy as np

from searchit.rerank import read_fold, read_texts, score
from searchit.serve import (
    CHOSEN,
    EXPORT,
    OPTIONS,
    SHIPPED_FOLD,
    FastModel,
    export_model,
    onnx_path,
    rerank_ids,
)

QUERIES, SEED, TARGET = 30, 0, 0.5


def check_export(number, texts):
    tokenizer, model = export_model(number)
    records = read_fold(EXPORT, number)["valid"][:2]
    queries, products = texts
    full = score(model, tokenizer, records, texts)
    fast = FastModel(number, "float32")
    gap = max(
        np.abs(fast(queries[str(r["query_id"])], [products[str(p)] for p in r["ids"]], 256) - full[r["query_id"]]).max()
        for r in records
    )
    ratio = onnx_path(number).stat().st_size / onnx_path(number, "float32").stat().st_size
    print(f"fold {number}: ONNX 32-bit differs from PyTorch by at most {gap:.5f}; 8-bit file is {ratio:.0%} of the size")
    assert gap < 0.001 and ratio < 0.3


def median_seconds(model, option, records, texts):
    queries, products = texts
    seconds = []
    for record in records:
        start = time.perf_counter()
        documents = [products[str(p)] for p in record["ids"]]
        rerank_ids(model, queries[str(record["query_id"])], record["ids"], documents, **option)
        seconds.append(time.perf_counter() - start)
    return float(np.median(seconds[1:]))


def main():
    if CHOSEN.exists():
        raise SystemExit(f"Speed already measured, the first run counts: {CHOSEN.read_text('utf-8')}")
    texts = read_texts(EXPORT)
    for number in range(5):
        check_export(number, texts)
    records = [r for number in range(5) for r in read_fold(EXPORT, number)["test"]]
    picked = [records[i] for i in np.random.default_rng(SEED).choice(len(records), QUERIES + 1, replace=False)]
    model, tried = FastModel(SHIPPED_FOLD), []
    for step, option in enumerate(OPTIONS, start=1):
        seconds = median_seconds(model, option, picked, texts)
        tried.append({**option, "step": step, "seconds": seconds})
        print(f"step {step}: 8-bit, {option['tokens']} tokens, {option['products']} products: median {seconds:.3f} s")
        if seconds < TARGET:
            CHOSEN.write_text(json.dumps({**option, "tried": tried}), encoding="utf-8")
            print(f"step {step} meets the {TARGET} s target")
            return
    raise SystemExit(f"STOP: no option is under {TARGET} s: {tried}")


if __name__ == "__main__":
    main()
