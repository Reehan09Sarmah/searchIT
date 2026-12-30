# Reranker Implementation Plan

**Goal:** Test whether a cross-encoder reorders RRF's top 50 better than RRF and dense alone.

**Spec:** `docs/learn/reranker.md`, `docs/decisions.md` (Reranker rows, amendment included).

### Tasks
1. Done: `searchit/rerank.py`, `scripts/export_rerank.py`, `notebooks/colab_reranker.ipynb`, `tests/test_rerank.py`.
2. Done: the user ran the notebook; results checked (`scripts/rerank_blanks.py`).
3. Done: 354 new blanks judged.
4. Done: scored once (`scripts/score_rerank.py`). Adopted.
5. Done: timing (`scripts/time_rerank.py`), examples and results in `docs/results.md`.
