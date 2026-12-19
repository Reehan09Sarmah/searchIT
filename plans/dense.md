# Dense Retrieval (Stage 2) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans. Steps use checkbox (`- [ ]`) syntax.

**Goal:** Dense retrieval with `bge-small-en-v1.5` and `bge-base-en-v1.5`: encode products once, exact FAISS search, scored on the same 5 folds and compared with BM25.

**Architecture:** `dense.py` builds the product text, encodes (sentence-transformers), and searches (`faiss.IndexFlatIP` on normalised vectors); `configs/dense.yaml` holds the settings; scripts encode, evaluate and compare; notebook 03 shows BM25 vs dense on the 5 queries of notebook 02.

**Tech Stack:** Python 3.11, torch (CPU build), sentence-transformers, faiss-cpu, numpy, pandas, pytest, ruff.

**Spec:** `docs/learn/dense.md`, `docs/learn/eval-metrics.md`, `docs/decisions.md`

## Global Constraints
- Code style (CLAUDE.md): short functions, clear names, very few comments.
- Product text order: name. class. category path. selected feature values (fixed order color, material, primarymaterial, style, finish, producttype; values only; duplicates removed). description cut to `description_words` (100).
- Max sequence length 256, normalised vectors, `IndexFlatIP`, top 500.
- Downloads stay in the project: uv cache `.cache/uv`, Hugging Face cache `.cache/huggingface` (passed as `cache_folder`); vectors in `data/embeddings/` (gitignored).
- Tests must not download a model: use a fake model object.
- Metrics, folds and paired comparison as for BM25; BM25 settings from `configs/bm25.yaml`.
- Description-length sweep (0/50/100/200) is NOT run until the user has seen the encoding time of one full encoding.
- No Claude co-author line in commits.

## Review Focus
- Product with missing description / class / category / features: text still built, no crash.
- Query not in model vocabulary or empty: returns a ranked list or `[]`, no crash.
- Fewer than k vectors: returns all.
- Vectors saved and loaded keep the product-id order.

---

### Task 1: dense.py + config + tests
**Files:** Create `src/searchit/dense.py`, `configs/dense.yaml`; Test `tests/test_dense.py`
**Interfaces — Produces:** `feature_values(features) -> list[str]`; `dense_text(row, description_words=100) -> str`; `DenseIndex(ids, vectors)` with `.search(vector, k) -> list[int]`; `DenseRetriever(model, index, query_prefix)` with `.search(query, k=500) -> list[int]`; `load_model(name, max_seq_length=256)`; `encode(model, texts, batch_size=64) -> np.ndarray`; `save_vectors(path, ids, vectors, info)`; `load_vectors(path) -> (ids, vectors)`.
- [ ] Failing tests (feature order and dedupe; text order and truncation; NaN fields; index search equals brute force; prefix added to queries only; save/load round trip), run, implement, run, ruff, commit.

### Task 2: overlap helper
**Files:** Modify `src/searchit/eval/compare.py`; Test `tests/test_compare.py`
**Produces:** `overlap_counts(ranked_a, ranked_b, relevant, k) -> dict` with `a_only, both, b_only, neither`.
- [ ] Failing test, implement, commit.

### Task 3: encode, evaluate, record
**Files:** Create `scripts/encode_products.py`, `scripts/run_dense.py`
- [ ] Time a sample of 500 products for each model; extrapolate; decide laptop vs Colab for bge-base.
- [ ] Encode bge-small (100 description words), record time, device, token-length stats (share of texts within 256 tokens).
- [ ] Encode bge-base (laptop, or Colab notebook `notebooks/colab_encode_products.ipynb`).
- [ ] Evaluate both models with query prefix on and off; choose prefix per fold on train queries only; report on test folds.
- [ ] Paired comparison vs BM25, overlap, results in `docs/results.md`; decisions in `docs/decisions.md`.

### Task 4: Notebook 03
**Files:** Create `notebooks/03_dense_examples.ipynb` (BM25 vs dense side by side for the 5 queries of notebook 02, plus missed relevant products for the bad ones).
- [ ] Build, execute, check every claim against the output, commit.

### Optional (not started): description-length sweep, Colab only
Re-encode with 0, 50, 100 (done) and 200 description words and compare, picking the value on the training queries of each fold.
Needs a full re-encoding per value, so run it on a Colab GPU, not the laptop (about 35 minutes each for bge-small on the laptop).
Needs `notebooks/colab_encode_products.ipynb` to take the number of words as a setting and to save `..._w{words}.npz`.
Skipped for now by decision of the user; only start when asked.

