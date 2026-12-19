# Hybrid retrieval (Stage 3) Implementation Plan

**Goal:** Merge BM25 and dense lists with Reciprocal Rank Fusion, tune it on training folds, and check the shortlist size on the hybrid list.

**Spec:** `docs/learn/rrf.md`, `docs/decisions.md` (primary metric, the bge-base rule: pre-registered before running).

## Global Constraints
- Primary metric: capped Recall@500. k and dense weight tuned per fold on train queries by it. NDCG@10 and oracle NDCG@10 are secondary and decide nothing.
- Grid: k in {10, 30, 60, 100} x dense weight in {0.5, 0.75, 1, 1.5, 2}, (60, 1) first. BM25 weight fixed at 1.
- Input lists 1000 deep; fused list cut to 1000; ties broken by product id.
- bge-base kept only if the paired capped Recall@500 interval vs the bge-small hybrid is above zero and the mean gain is at least 0.01.
- Code style: short functions, very few comments. No Claude co-author line in commits.

## Review Focus
- A product in one list only still appears; an empty list gives the other list unchanged.
- Equal scores: order is by product id, so reruns are identical.

### Task 1: `searchit/hybrid.py`
- `rrf(ranked_lists, weights, k=60) -> list[int]` and `fuse(bm25_ranked, dense_ranked, k=60, dense_weight=1.0, depth=1000)`.
- Tests: the hand example from `docs/learn/rrf.md` (order A C B E D; weighted A C B D E), tie by id, one empty list, depth cut.

### Task 2: `scripts/run_hybrid.py` and `configs/hybrid.yaml`
- Rank all queries once per input (depth 1000), grid-fuse, tune per fold, score, paired comparisons (vs BM25, vs dense, bge-base vs bge-small), apply the rule, recall curve and oracle curve on the tuned hybrid.
- `configs/hybrid.yaml` records the winning model and the settings tuned on all queries.

### Task 3: notebook `05_hybrid_examples.ipynb`
- The same 5 queries, BM25, dense and hybrid top 10 side by side; for "oriental vanity" also the number of Exact products in the labels.

### Task 4: results and decisions
- Results in `docs/results.md`, decisions in `docs/decisions.md`; commit locally.
