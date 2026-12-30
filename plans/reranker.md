# Reranker Implementation Plan

**Goal:** Test whether a cross-encoder reorders RRF's top 50 better than RRF and dense alone.

**Spec:** `docs/learn/reranker.md`, `docs/decisions.md` (Reranker rows, amendment included).

### Tasks
1. Done: `searchit/rerank.py`, `scripts/export_rerank.py`, `notebooks/colab_reranker.ipynb`, `tests/test_rerank.py`.
2. STOP. The user runs the notebook and brings `rerank_results.zip` back to `data/rerank/results/`.
3. Write both rerankers' top 10s; the frozen judge labels every new blank. No scores yet.
4. Score: original and filled side by side, intervals and redraws against RRF and dense (v1 for information). Stop if a top-10 pair has no label.
5. Time 50 products for one query on the laptop CPU; notebook of examples; results in `docs/results.md`.
