# Results

## BM25 baseline

Both variants use `k1 = 1.5`, `b = 0.75` (not tuned yet), tokens = lowercase letters and digits, no stop words, no stemming.
Each run ranks all 42,994 products for each query and keeps the top 500.

- **(a)** name x3 + class + category hierarchy + description
- **(b)** (a) + values of the features `color`, `material`, `primarymaterial`, `style`, `finish`, `producttype`

5-fold split by query (seed 0, 96 test queries per fold). Each cell is the mean over the 5 folds ± standard deviation across folds.
"Relevant" for recall = Exact or Partial.

| variant | capped Recall@500 | Recall@500 | NDCG@10 |
|---|---|---|---|
| (a) name x3 + class + category + description | 0.782 ± 0.015 | 0.716 ± 0.021 | 0.718 ± 0.036 |
| (b) (a) + selected feature values | 0.785 ± 0.016 | 0.719 ± 0.021 | 0.724 ± 0.035 |

Reproduce: `uv run python scripts/run_bm25.py` (about 15 seconds).

### Per-fold difference (b minus a)

| fold | 1 | 2 | 3 | 4 | 5 |
|---|---|---|---|---|---|
| capped Recall@500 | -0.004 | +0.006 | +0.006 | +0.004 | +0.004 |
| NDCG@10 | +0.008 | +0.005 | +0.001 | -0.001 | +0.014 |

### What it means
- **BM25 finds most of what exists.** In the top 500 it catches about 78% of the most it could catch (capped recall), and about 72% of all Exact+Partial products. NDCG@10 of about 0.72 means the top of the list is already mostly well ordered.
- **Adding feature values (b) helps only a little:** +0.003 capped recall and +0.006 NDCG. It is better in 4 of 5 folds for capped recall and in 4 of 5 for NDCG, but each gain is far smaller than the fold-to-fold spread (about 0.02 to 0.04). Read it as "slightly better, not proven".
- **Why so little?** The product name and description already contain most of these words (colour, material, style), so repeating them adds little new information.
- **Caveat on the numbers:** products nobody judged count as a miss. If the products in the labels came from search systems like this one, BM25 may look better than it would against a fresh, fully judged catalog. Compare methods against each other, not against an absolute target.

### What we do next
Tune `k1` and `b` (on the train folds only), try stemming, and use these numbers as the line later methods (embeddings, RRF) must beat.
