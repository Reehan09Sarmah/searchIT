# Learning to rank (Stage 5) Implementation Plan

**Goal:** A LambdaMART ranker that reorders the hybrid's top 500, scored 5-fold by query, adopted only by the pre-registered rule.

**Spec:** `docs/learn/ranker.md`, `docs/decisions.md` (all ranker rows, written before any run).

## Global Constraints
- 13 features from the fixed list in `searchit/features.py`; `query_class`, labels, gains and `query_id` are never features.
- `label_gain = [0, 1, 2]`; objective `lambdarank`; at most 500 trees, stop after 50 rounds; 12 settings per variant per fold.
- Variants: A (unjudged = 0) and B (judged rows only); the one with the higher validation NDCG@10 is "the ranker" per fold.
- Adopt only if the paired 95% interval of the NDCG@10 gain over the RRF order is above zero and the mean gain is at least 0.01.
- The final run is done by the user in their own terminal; a 1-fold `--quick` smoke test checks the code only and its numbers are discarded.
- No Claude co-author line in commits.

### Tasks
1. `searchit/features.py` + `scripts/build_features.py`: the 240,000-row features table (`data/features/shortlist.csv`). Tests: feature allowlist, RRF score, overlap.
2. `searchit/ranker.py`: fit, settings search, scoring per query. Tests on synthetic data.
3. `scripts/train_ranker.py`: tqdm over folds, LightGBM log every 10 trees, early-stopping message, curves, importance, ablation, paired tables, `data/ranker/summary.md` and `run.json`.
4. After the user's run: `notebooks/06_ranker_examples.ipynb` (curves, five queries, "oriental vanity"), `docs/results.md`, `docs/decisions.md`, push.
