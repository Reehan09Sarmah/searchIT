import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch
import transformers
from tqdm.auto import tqdm
from transformers import AutoModelForSequenceClassification, AutoTokenizer

try:
    from searchit.eval.metrics import mean_skipping_none, ndcg_at_k
except ImportError:
    from metrics import mean_skipping_none, ndcg_at_k

MODEL = "cross-encoder/ms-marco-MiniLM-L6-v2"
REVISION = "233902d25c440f23af6f7d6e94d2946bac0bee0a"
MAX_TOKENS = 256
LEARNING_RATE = 2e-5
EPOCHS = 4
BATCH = 32
MERGE_K = 100
LOSSES = ("pointwise", "listwise")
PARTS = ("train", "valid", "test")


def order_by_score(ids, scores):
    return [ids[i] for i in np.argsort(-np.asarray(scores), kind="stable")]


def merged_order(ids, scores):
    place = {p: rank for rank, p in enumerate(order_by_score(ids, scores), start=1)}
    points = {p: 1 / (MERGE_K + rank) + 1 / (MERGE_K + place[p]) for rank, p in enumerate(ids, start=1)}
    return sorted(ids, key=lambda p: -points[p])


ORDERS = {"alone": order_by_score, "merged": merged_order}


def split_records(top, gains, fit_ids, valid_ids, test_ids):
    train = [
        {"query_id": q, "ids": [p for p in top[q] if p in gains[q]],
         "labels": [gains[q][p] for p in top[q] if p in gains[q]]}
        for q in fit_ids
    ]
    valid = [
        {"query_id": q, "ids": top[q], "labels": [gains[q].get(p) for p in top[q]], "gains": gains[q]}
        for q in valid_ids
    ]
    test = [{"query_id": q, "ids": top[q]} for q in test_ids]
    return {"train": [r for r in train if r["ids"]], "valid": valid, "test": test}


def valid_score(records, scores, order):
    values = []
    for record in records:
        gains = {int(p): g for p, g in record["gains"].items()}
        ranked = ORDERS[order](record["ids"], scores[record["query_id"]])
        values.append(ndcg_at_k([p for p in ranked if p in gains], gains, 10))
    return mean_skipping_none(values)


def choose(results):
    names = list(ORDERS)
    return min(results, key=lambda r: (-r["valid"], names.index(r["order"]), LOSSES.index(r["loss"]), r["epochs"]))


def lambda_loss(scores, gains):
    ranks = torch.argsort(torch.argsort(scores.detach(), descending=True))
    discount = torch.where(ranks < 10, 1 / torch.log2(ranks + 2.0), 0.0)
    best = torch.sort(gains, descending=True).values[:10]
    ideal = (best / torch.log2(torch.arange(len(best), device=gains.device) + 2.0)).sum()
    gap = gains[:, None] - gains[None, :]
    weight = gap.abs() * (discount[:, None] - discount[None, :]).abs() / ideal.clamp(min=1e-9)
    loss = torch.nn.functional.softplus(scores[None, :] - scores[:, None])
    return (weight * loss)[gap > 0].sum()


def read_fold(folder, number):
    return {
        part: [json.loads(line) for line in (Path(folder) / f"fold{number}_{part}.jsonl").read_text("utf-8").splitlines()]
        for part in PARTS
    }


def read_texts(folder):
    return tuple(json.loads((Path(folder) / f"{name}.json").read_text("utf-8")) for name in ("queries", "products"))


def fingerprint(folder, number):
    digest = hashlib.sha256()
    for name in [*(f"fold{number}_{part}.jsonl" for part in PARTS), "queries.json", "products.json", "rerank.py"]:
        path = Path(folder) / name
        digest.update(path.read_bytes() if path.exists() else b"")
    return digest.hexdigest()[:12]


def device_name():
    return "cuda" if torch.cuda.is_available() else "cpu"


def load_model():
    tokenizer = AutoTokenizer.from_pretrained(MODEL, revision=REVISION)
    model = AutoModelForSequenceClassification.from_pretrained(MODEL, revision=REVISION)
    return tokenizer, model.float().to(device_name())


def logits(model, tokenizer, queries, documents):
    batch = tokenizer(
        queries, documents, truncation=True, max_length=MAX_TOKENS, padding=True, return_tensors="pt"
    ).to(model.device)
    with torch.autocast(model.device.type, enabled=model.device.type == "cuda"):
        return model(**batch).logits[:, 0].float()


@torch.no_grad()
def score(model, tokenizer, records, texts, label="scoring"):
    queries, products = texts
    model.eval()
    return {
        r["query_id"]: logits(
            model, tokenizer, [queries[str(r["query_id"])]] * len(r["ids"]), [products[str(p)] for p in r["ids"]]
        ).tolist()
        for r in tqdm(records, desc=label, leave=False)
    }


def steps(records, loss, rng):
    if loss == "listwise":
        return [[(records[i]["query_id"], p, g) for p, g in zip(records[i]["ids"], records[i]["labels"])]
                for i in rng.permutation(len(records))]
    pairs = [(r["query_id"], p, g) for r in records for p, g in zip(r["ids"], r["labels"])]
    shuffled = [pairs[i] for i in rng.permutation(len(pairs))]
    return [shuffled[i:i + BATCH] for i in range(0, len(shuffled), BATCH)]


def train_epoch(model, tokenizer, optimizer, scaler, batches, loss, texts, label):
    queries, products = texts
    model.train()
    for batch in tqdm(batches, desc=label, leave=False):
        out = logits(model, tokenizer, [queries[str(q)] for q, _, _ in batch], [products[str(p)] for _, p, _ in batch])
        gains = torch.tensor([g for _, _, g in batch], dtype=torch.float, device=model.device)
        value = (lambda_loss(out, gains) if loss == "listwise"
                 else torch.nn.functional.binary_cross_entropy_with_logits(out, gains / 2))
        optimizer.zero_grad()
        scaler.scale(value).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(optimizer)
        scaler.update()


def write_json(path, content):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(content), encoding="utf-8")
    temporary.replace(path)


def with_ids(records, scores):
    return {r["query_id"]: {"ids": r["ids"], "scores": scores[r["query_id"]]} for r in records}


def run_fold(folder, number, out, limit=None, epochs=EPOCHS):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    done, stamp = out / f"fold{number}.json", fingerprint(folder, number)
    if done.exists() and json.loads(done.read_text("utf-8"))["fingerprint"] == stamp:
        print(f"fold {number}: already done, skipped")
        return json.loads(done.read_text("utf-8"))
    data = {part: records[:limit] for part, records in read_fold(folder, number).items()}
    texts = read_texts(folder)
    results, best, seconds, pairs_done = [], None, 0.0, 0
    for loss in LOSSES:
        torch.manual_seed(number)
        rng = np.random.default_rng(number)
        tokenizer, model = load_model()
        optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=0.01)
        scaler = torch.amp.GradScaler("cuda", enabled=device_name() == "cuda")
        for epoch in range(1, epochs + 1):
            label = f"fold {number} {loss} epoch {epoch}/{epochs}"
            start = time.perf_counter()
            batches = steps(data["train"], loss, rng)
            train_epoch(model, tokenizer, optimizer, scaler, batches, loss, texts, label)
            scores = score(model, tokenizer, data["valid"], texts, "validation")
            seconds += time.perf_counter() - start
            pairs_done += sum(map(len, batches)) + sum(len(r["ids"]) for r in data["valid"])
            for order in ORDERS:
                result = {"loss": loss, "epochs": epoch, "order": order, "valid": valid_score(data["valid"], scores, order)}
                results.append(result)
                print(f"{label}, {order}: validation NDCG@10 {result['valid']:.4f}")
                if best is None or choose([best[0], result]) is result:
                    weights = {name: value.detach().cpu().clone() for name, value in model.state_dict().items()}
                    best = (result, weights, scores)
    choice, weights, valid_scores = best
    model.load_state_dict(weights)
    model.save_pretrained(out / f"fold{number}_model")
    tokenizer.save_pretrained(out / f"fold{number}_model")
    content = {
        "fold": number, "choice": choice, "results": results,
        "valid": with_ids(data["valid"], valid_scores),
        "test": with_ids(data["test"], score(model, tokenizer, data["test"], texts, "test queries")),
        "seconds_per_pair": seconds / pairs_done, "fingerprint": stamp, "limit": limit,
        "versions": {"torch": torch.__version__, "transformers": transformers.__version__, "device": device_name()},
    }
    write_json(done, content)
    print(f"fold {number} saved: chose {choice['loss']}, {choice['epochs']} epoch(s), order {choice['order']}")
    return content


def run_untrained(folder, out):
    done = Path(out) / "untrained.json"
    if done.exists():
        print("untrained: already done, skipped")
        return
    records = [r for number in range(5) for r in read_fold(folder, number)["test"]]
    tokenizer, model = load_model()
    done.parent.mkdir(parents=True, exist_ok=True)
    write_json(done, {"scores": with_ids(records, score(model, tokenizer, records, read_texts(folder), "untrained"))})
    print(f"untrained: {len(records)} queries saved")
