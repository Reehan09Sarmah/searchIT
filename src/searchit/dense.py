import json
import re
from pathlib import Path

import faiss
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
CACHE_DIR = ROOT / ".cache" / "huggingface"
EMBEDDINGS_DIR = ROOT / "data" / "embeddings"
FEATURE_ORDER = ["color", "material", "primarymaterial", "style", "finish", "producttype"]
QUERY_PREFIX = "Represent this sentence for searching relevant passages: "


def feature_values(features):
    found = {name: [] for name in FEATURE_ORDER}
    for part in features.split("|") if isinstance(features, str) else []:
        name, sep, value = part.partition(":")
        name = name.strip().lower()
        if sep and name in found and value.strip():
            found[name].append(value.strip().lower())
    values = [value for name in FEATURE_ORDER for value in found[name]]
    return list(dict.fromkeys(values))


def _clean(text):
    return text.strip() if isinstance(text, str) else ""


def dense_text(row, description_words=100):
    description = " ".join(_clean(row["product_description"]).split()[:description_words])
    parts = [
        _clean(row["product_name"]),
        _clean(row["product_class"]),
        _clean(row["category hierarchy"]),
        ", ".join(feature_values(row["product_features"])),
        description,
    ]
    return ". ".join(part for part in parts if part)


def load_model(name, max_seq_length=256):
    from sentence_transformers import SentenceTransformer

    try:
        model = SentenceTransformer(name, cache_folder=str(CACHE_DIR), local_files_only=True)
    except OSError:
        model = SentenceTransformer(name, cache_folder=str(CACHE_DIR))
    model.max_seq_length = max_seq_length
    return model


def encode(model, texts, batch_size=64, show_progress=True):
    return model.encode(
        texts, batch_size=batch_size, normalize_embeddings=True,
        convert_to_numpy=True, show_progress_bar=show_progress,
    ).astype("float32")


def vectors_path(model_name, description_words, directory=EMBEDDINGS_DIR):
    slug = re.sub(r"[^A-Za-z0-9]+", "-", model_name.split("/")[-1]).strip("-")
    return Path(directory) / f"{slug}_w{description_words}.npz"


def save_vectors(path, ids, vectors, info):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, ids=np.asarray(ids), vectors=vectors)
    path.with_suffix(".json").write_text(json.dumps(info, indent=2), encoding="utf-8")


def load_vectors(path):
    data = np.load(path)
    return data["ids"], data["vectors"]


class DenseIndex:
    def __init__(self, ids, vectors):
        self.ids = np.asarray(ids)
        self.index = faiss.IndexFlatIP(vectors.shape[1])
        self.index.add(np.ascontiguousarray(vectors, dtype="float32"))

    def search(self, vector, k=500):
        _, positions = self.index.search(np.asarray(vector, dtype="float32").reshape(1, -1), k)
        return [int(self.ids[p]) for p in positions[0] if p >= 0]


class DenseRetriever:
    def __init__(self, model, index, query_prefix):
        self.model, self.index, self.query_prefix = model, index, query_prefix

    def encode_query(self, query):
        text = QUERY_PREFIX + query if self.query_prefix else query
        return self.model.encode(text, normalize_embeddings=True)

    def search(self, query, k=500):
        return self.index.search(self.encode_query(query), k)
