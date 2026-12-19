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

### Paired comparison, (b) vs (a)
The fold averages hide which queries changed. Here each query is scored under both variants and we look at the
difference (b minus a) over all 479 scorable queries. The interval is a paired bootstrap (10,000 resamples of queries, 95%).

| metric | mean diff | 95% CI | improved | worse | same |
|---|---|---|---|---|---|
| capped Recall@500 | +0.0032 | [-0.0002, +0.0063] | 29.6% | 19.8% | 50.5% |
| NDCG@10 | +0.0053 | [+0.0004, +0.0106] | 22.1% | 17.5% | 60.3% |

Reproduce: `uv run python scripts/run_bm25.py`.

### What it means
- **BM25 finds most of what exists.** In the top 500 it catches about 78% of the most it could catch (capped recall), and about 72% of all Exact+Partial products. NDCG@10 of about 0.72 means the top of the list is already mostly well ordered.
- **Adding feature values (b) helps a tiny amount.** NDCG@10 improves by +0.005 and the interval just clears zero ([+0.0004, +0.0106]); for capped recall the interval includes zero. Most queries (50% to 60%) do not change at all, and about 1 in 5 gets worse. So (b) is probably slightly better, and the gain is too small to matter much. We use (b) from here on.
- **Why so little?** The product name and description already contain most of these words (colour, material, style), so repeating them adds little new information.
- **Caveat on absolute numbers:** products nobody judged count as misses, so scores are pushed *down*. On the other side, the labeled products may have been chosen using search systems like BM25 (label pooling), which may favor BM25 and push scores *up*. The net direction is unknown. Compare methods against each other on the same queries, not against an absolute target.

## BM25 tuning (`k1` and `b`)
Variant (b), grid `k1` in {0.8, 1.0, 1.2, 1.5, 1.8, 2.0} and `b` in {0.3, 0.45, 0.6, 0.75, 0.9} (30 settings, includes the default 1.5 / 0.75).
For each fold the best setting is chosen **using only the 4 training groups of queries**, then scored on the held-out test group.
Two objectives were tried: NDCG@10 and capped Recall@500.

Settings chosen on the train folds:

| fold | by NDCG@10 | by capped Recall@500 |
|---|---|---|
| 1 | k1=2.0, b=0.6 | k1=2.0, b=0.45 |
| 2 | k1=2.0, b=0.6 | k1=2.0, b=0.3 |
| 3 | k1=1.8, b=0.45 | k1=2.0, b=0.3 |
| 4 | k1=1.8, b=0.45 | k1=2.0, b=0.6 |
| 5 | k1=2.0, b=0.45 | k1=2.0, b=0.3 |

Test-fold results (mean ± std over 5 folds):

| setting | capped Recall@500 | NDCG@10 |
|---|---|---|
| default k1=1.5, b=0.75 | 0.785 ± 0.016 | 0.724 ± 0.035 |
| tuned for NDCG@10 | 0.791 ± 0.016 | 0.728 ± 0.036 |
| tuned for capped Recall@500 | 0.790 ± 0.016 | 0.731 ± 0.033 |

Tuned minus default, per query (all queries, paired bootstrap 95% CI):

| tuned for | metric | mean diff | 95% CI | improved | worse | same |
|---|---|---|---|---|---|---|
| NDCG@10 | capped Recall@500 | +0.0056 | [+0.0007, +0.0092] | 38.0% | 14.2% | 47.8% |
| NDCG@10 | NDCG@10 | +0.0044 | [-0.0008, +0.0096] | 30.1% | 23.8% | 46.1% |
| capped Recall@500 | capped Recall@500 | +0.0051 | [+0.0002, +0.0089] | 38.8% | 16.9% | 44.3% |
| capped Recall@500 | NDCG@10 | +0.0067 | [-0.0005, +0.0140] | 32.2% | 25.7% | 42.2% |

Reproduce: `uv run python scripts/tune_bm25.py` (about 35 seconds).

### What it means
- **Tuning helps very little.** On the test folds NDCG@10 moves from 0.724 to 0.728 (+0.004) and capped recall from 0.785 to 0.790 (+0.005). Both are far smaller than the fold-to-fold spread, and the NDCG intervals include zero. The only gains that clear zero are small recall gains.
- **The score surface is flat.** Across all 30 settings the average NDCG@10 stays between 0.711 and 0.731 (looking at all queries; for orientation only, not used for the choice). BM25 is not sensitive to these two knobs here.
- **Direction is consistent:** a higher `k1` (1.8 to 2.0, repeats count for longer) and a lower `b` (0.3 to 0.6, less penalty for long text) are chosen in every fold. That makes sense for this data: long descriptions carry real information.
- **The grid edge:** `k1 = 2.0` is the top of the grid and was chosen in most folds, so the true optimum may be a bit higher. The expected extra gain is small (the surface is flat), so we did not extend the grid.

### Chosen values going forward
**`k1 = 1.8`, `b = 0.45`** was chosen by NDCG@10 in 2 of the 5 folds, is a grid neighbour of the other three folds' choices, and scores 0.730 on all queries, within 0.001 of the best single setting (`k1 = 2.0`, `b = 0.6`: 0.731). The pair is stored in `configs/bm25.yaml` and used by the project (`build_index`, the examples notebook). `BM25Index` itself keeps 1.5 / 0.75 as library defaults, which the experiment scripts compare against. The honest score for it is the "tuned" row above (NDCG@10 about 0.73), not a number measured on all queries.

### What we do next
Use these BM25 numbers as the line that later methods (embeddings, RRF) must beat. Failures that BM25 cannot fix with knobs (store name in the query, vague queries) are in `notebooks/02_bm25_examples.ipynb`.

## BM25 shortlist size (Recall@k)

How much of what exists is in the top `k`? BM25 with `configs/bm25.yaml` settings (`k1 = 1.8`, `b = 0.45`, variant (b)),
plain Recall@k averaged over the 5 test folds (mean ± std across folds). "Exact + Partial" counts every relevant product;
"Exact only" counts just the best ones (queries with no Exact product are skipped for that column).

| k | Recall@k, Exact + Partial | Recall@k, Exact only |
|---|---|---|
| 50 | 0.248 ± 0.023 | 0.531 ± 0.036 |
| 100 | 0.386 ± 0.019 | 0.660 ± 0.034 |
| 200 | 0.542 ± 0.023 | 0.774 ± 0.038 |
| 300 | 0.628 ± 0.020 | 0.818 ± 0.030 |
| 500 | 0.723 ± 0.021 | 0.860 ± 0.032 |
| 1000 | 0.835 ± 0.021 | 0.909 ± 0.031 |

**Where it flattens:** Exact-only recall bends around k = 200 to 300 (0.77 to 0.82) and then adds only about 2 points per extra 100 products (about 1 point beyond 500); Exact + Partial has no clear plateau and still rises at 1000 (0.84), because a typical query has about 170 relevant products.

Plot and the gain-per-extra-100 table: `notebooks/04_shortlist_size.ipynb`. We repeat this for the hybrid list in Stage 3 before fixing the shortlist size.

### Ceiling for a perfect ranker (oracle NDCG@10)
Take BM25's top `k`, sort it by the true labels (best first), and compute NDCG@10. This is the best a re-ranker could do from a shortlist of that size
(unjudged products count as 0). For comparison, BM25's own ordering scores NDCG@10 of about 0.73.

| k | oracle NDCG@10 |
|---|---|
| 10 | 0.777 ± 0.034 |
| 20 | 0.864 ± 0.034 |
| 50 | 0.919 ± 0.021 |
| 100 | 0.942 ± 0.015 |
| 200 | 0.958 ± 0.010 |
| 300 | 0.962 ± 0.010 |
| 500 | 0.968 ± 0.010 |
| 1000 | 0.979 ± 0.006 |

**Where it flattens:** the ceiling flattens around k = 100 to 200 (0.94 to 0.96); beyond 200 it adds about one point or less up to 1000, so a re-ranker gains little from products ranked past about 200.

