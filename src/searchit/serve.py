import json
import time
from functools import lru_cache

import numpy as np
import onnxruntime as ort
import torch
from onnxruntime.quantization import QuantType, quantize_dynamic
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from searchit.bm25 import build_index
from searchit.config import load_config
from searchit.data import load_products
from searchit.dense import (
    ROOT,
    DenseIndex,
    DenseRetriever,
    dense_text,
    load_model,
    load_vectors,
    vectors_path,
)
from searchit.hybrid import fuse
from searchit.rerank import order_by_score

EXPORT = ROOT / "data" / "rerank" / "searchit-rerank"
RESULTS = ROOT / "data" / "rerank" / "results"
ONNX_DIR = ROOT / "data" / "rerank" / "onnx"
CHOSEN = ONNX_DIR / "chosen.json"
SHIPPED_FOLD = 1
CANDIDATES = 50
OPTIONS = ({"tokens": 256, "products": 50}, {"tokens": 128, "products": 50}, {"tokens": 128, "products": 30})
INPUTS = ("input_ids", "attention_mask", "token_type_ids")


def load_fold_model(number):
    folder = RESULTS / f"fold{number}_model"
    tokenizer = AutoTokenizer.from_pretrained(folder)
    return tokenizer, AutoModelForSequenceClassification.from_pretrained(folder).float().eval()


def onnx_path(number, kind="int8"):
    return ONNX_DIR / f"fold{number}_{kind}.onnx"


class Scores(torch.nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, input_ids, attention_mask, token_type_ids):
        return self.model(input_ids=input_ids, attention_mask=attention_mask, token_type_ids=token_type_ids).logits[:, 0]


def export_model(number):
    ONNX_DIR.mkdir(parents=True, exist_ok=True)
    tokenizer, model = load_fold_model(number)
    example = tokenizer(["a search"] * 2, ["a product", "another, longer product"], padding=True, return_tensors="pt")
    torch.onnx.export(
        Scores(model), tuple(example[name] for name in INPUTS), str(onnx_path(number, "float32")),
        input_names=list(INPUTS), output_names=["scores"], opset_version=17, dynamo=False,
        dynamic_axes={**{name: {0: "pairs", 1: "tokens"} for name in INPUTS}, "scores": {0: "pairs"}},
    )
    quantize_dynamic(onnx_path(number, "float32"), onnx_path(number), weight_type=QuantType.QInt8)
    return tokenizer, model


class FastModel:
    def __init__(self, number, kind="int8"):
        self.tokenizer = AutoTokenizer.from_pretrained(RESULTS / f"fold{number}_model")
        self.session = ort.InferenceSession(str(onnx_path(number, kind)), providers=["CPUExecutionProvider"])

    def __call__(self, query, documents, max_tokens):
        batch = self.tokenizer(
            [query] * len(documents), documents, truncation=True, max_length=max_tokens, padding=True, return_tensors="np"
        )
        return self.session.run(None, {name: batch[name].astype(np.int64) for name in INPUTS})[0]


def rerank_ids(scorer, query, ids, documents, tokens, products):
    head = ids[:products]
    scores = [float(s) for s in scorer(query, documents[:products], tokens)]
    return order_by_score(head, scores) + ids[products:], dict(zip(head, scores, strict=True))


def _timed(times, name, function):
    start = time.perf_counter()
    value = function()
    times[name] = time.perf_counter() - start
    return value


class Searcher:
    def __init__(self, bm25, retriever, hybrid, scorer, products, words, settings):
        self.bm25, self.retriever, self.hybrid, self.scorer = bm25, retriever, hybrid, scorer
        self.products, self.words, self.settings = products.set_index("product_id"), words, settings

    def candidates(self, query, times):
        depth = self.hybrid["depth"]
        bm25 = _timed(times, "BM25", lambda: self.bm25.search(query, depth))
        vector = _timed(times, "search to vector", lambda: self.retriever.encode_query(query))
        dense = _timed(times, "dense search", lambda: self.retriever.index.search(vector, depth))
        return _timed(times, "RRF", lambda: fuse(bm25, dense, self.hybrid["k"], self.hybrid["dense_weight"], depth)[:CANDIDATES])

    def rerank(self, query, ids):
        documents = [dense_text(self.products.loc[p], self.words) for p in ids]
        return rerank_ids(self.scorer, query, ids, documents, self.settings["tokens"], self.settings["products"])

    def search(self, query, k=10):
        times = {}
        ids = self.candidates(query, times)
        ranked, scores = _timed(times, "reranker", lambda: self.rerank(query, ids))
        found = []
        for product_id in ranked[:k]:
            row = self.products.loc[product_id]
            found.append({
                "product_id": int(product_id), "name": row["product_name"],
                "class": row["product_class"] if isinstance(row["product_class"], str) else "",
                "score": float(1 / (1 + np.exp(-scores[product_id]))),
            })
        return found, times


def load_searcher():
    dense, hybrid = load_config("dense"), load_config("hybrid")
    products = load_products()
    retriever = DenseRetriever(
        load_model(dense["model"], dense["max_seq_length"]),
        DenseIndex(*load_vectors(vectors_path(dense["model"], dense["description_words"]))), dense["query_prefix"],
    )
    settings = json.loads(CHOSEN.read_text("utf-8"))
    return Searcher(build_index(products), retriever, hybrid, FastModel(SHIPPED_FOLD), products,
                    dense["description_words"], settings)


@lru_cache(maxsize=1)
def _searcher():
    return load_searcher()


def search(query):
    return _searcher().search(query)[0]
