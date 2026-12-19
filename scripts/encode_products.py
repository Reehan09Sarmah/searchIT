import argparse
import platform
import time

import numpy as np

from searchit.data import load_products
from searchit.dense import dense_text, encode, load_model, save_vectors, vectors_path


def token_stats(model, texts, limit):
    lengths = [len(ids) for ids in model.tokenizer(texts, add_special_tokens=True)["input_ids"]]
    return {
        "mean_tokens": float(np.mean(lengths)),
        "p95_tokens": float(np.percentile(lengths, 95)),
        "share_within_limit": float(np.mean(np.array(lengths) <= limit)),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("model")
    parser.add_argument("--words", type=int, default=100)
    parser.add_argument("--max-length", type=int, default=256)
    parser.add_argument("--limit", type=int, default=0, help="sample size for a timing test; nothing is saved")
    args = parser.parse_args()

    products = load_products()
    if args.limit:
        products = products.sample(args.limit, random_state=0)
    texts = [dense_text(row, args.words) for _, row in products.iterrows()]

    start = time.perf_counter()
    model = load_model(args.model, args.max_length)
    load_seconds = time.perf_counter() - start

    start = time.perf_counter()
    vectors = encode(model, texts)
    seconds = time.perf_counter() - start
    info = {
        "model": args.model, "dimensions": int(vectors.shape[1]), "products": len(texts),
        "description_words": args.words, "max_seq_length": args.max_length,
        "encoding_seconds": round(seconds, 1), "model_load_seconds": round(load_seconds, 1),
        "device": f"{platform.processor() or platform.machine()} (CPU)",
        **token_stats(model, texts, args.max_length),
    }
    if args.limit:
        info["projected_full_minutes"] = round(seconds / len(texts) * 42994 / 60, 1)
        print(info)
        return
    save_vectors(vectors_path(args.model, args.words), products["product_id"], vectors, info)
    print(info)


main()
