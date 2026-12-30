import json

from searchit.eval.compare import paired_comparison
from searchit.eval.metrics import mean_skipping_none, ndcg_at_k
from searchit.rerank import order_by_score, read_fold, read_texts, score
from searchit.serve import CHOSEN, EXPORT, FastModel, load_fold_model, rerank_ids

LIMIT = -0.01
OUT = EXPORT.parent / "fast_check.json"


def ndcg(ranked, gains):
    return ndcg_at_k([p for p in ranked if p in gains], gains, 10)


def main():
    settings = json.loads(CHOSEN.read_text("utf-8"))
    texts = read_texts(EXPORT)
    queries, products = texts
    slow, fast = {}, {}
    for number in range(5):
        records = read_fold(EXPORT, number)["valid"]
        tokenizer, model = load_fold_model(number)
        full, quick = score(model, tokenizer, records, texts), FastModel(number)
        for r in records:
            q, gains = r["query_id"], {int(p): g for p, g in r["gains"].items()}
            ranked, _ = rerank_ids(quick, queries[str(q)], r["ids"], [products[str(p)] for p in r["ids"]],
                                   settings["tokens"], settings["products"])
            slow.setdefault(q, []).append(ndcg(order_by_score(r["ids"], full[q]), gains))
            fast.setdefault(q, []).append(ndcg(ranked, gains))
        print(f"fold {number}: {len(records)} validation searches done", flush=True)
    slow, fast = ({q: mean_skipping_none(v) for q, v in side.items()} for side in (slow, fast))
    result = paired_comparison(slow, fast)
    result.update(slow=mean_skipping_none(slow.values()), fast=mean_skipping_none(fast.values()), searches=len(slow))
    OUT.write_text(json.dumps(result), encoding="utf-8")
    print(f"{result['searches']} searches ({result['n']} scorable): slow {result['slow']:.4f}, fast {result['fast']:.4f}, "
          f"change {result['mean_diff']:+.4f} [{result['ci_low']:+.4f}, {result['ci_high']:+.4f}]")
    if result["ci_low"] < LIMIT:
        raise SystemExit(f"STOP: the lower end is below {LIMIT}")


if __name__ == "__main__":
    main()
