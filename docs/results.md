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

**Caveat:** deeper ranks contain more unjudged products, which count as 0 here, so the ceiling past about 200 is probably underestimated: some unjudged products may in fact be relevant. The flattening is therefore partly a property of the labels, not only of the search.

## Dense retrieval (Stage 2)

Setup: product text as in `docs/learn/dense.md` (name, class, category path, selected feature values, description cut to 100 words), max length 256 tokens, normalised vectors, exact FAISS `IndexFlatIP`, top 500, no fine-tuning.
Same 5 folds (seed 0), same metrics, relevant = Exact or Partial. BM25 uses the `configs/bm25.yaml` settings (`k1 = 1.8`, `b = 0.45`, variant (b)).
The query prefix (on or off) is chosen per fold using only the training queries (by NDCG@10), then scored on the test queries; it chose **on** in all 5 folds.

| system | capped Recall@500 | Recall@500 | NDCG@10 |
|---|---|---|---|
| BM25 (`configs/bm25.yaml`) | 0.789 ± 0.017 | 0.723 ± 0.021 | 0.731 ± 0.035 |
| bge-small-en-v1.5, query prefix on | 0.764 ± 0.026 | 0.697 ± 0.034 | 0.739 ± 0.025 |
| bge-small-en-v1.5, query prefix off | 0.754 ± 0.025 | 0.687 ± 0.033 | 0.723 ± 0.021 |
| **bge-small-en-v1.5, prefix chosen on train folds (= on)** | 0.764 ± 0.026 | 0.697 ± 0.034 | 0.739 ± 0.025 |
| bge-base-en-v1.5 (768 numbers), query prefix on | 0.781 ± 0.020 | 0.714 ± 0.028 | 0.745 ± 0.026 |
| bge-base-en-v1.5, query prefix off | 0.779 ± 0.019 | 0.713 ± 0.027 | 0.734 ± 0.027 |
| **bge-base-en-v1.5, prefix chosen on train folds (= on)** | 0.781 ± 0.020 | 0.714 ± 0.028 | 0.745 ± 0.026 |

Reproduce: `uv run python scripts/encode_products.py BAAI/bge-small-en-v1.5` then `uv run python scripts/run_dense.py`.

### Encoding time and size
| model | device | time to encode 42,994 products | file |
|---|---|---|---|
| bge-small-en-v1.5 | laptop CPU (Intel, torch CPU build) | **2,076 s (34.6 min)**, plus 80 s to load the model | 66 MB |
| bge-base-en-v1.5 | laptop CPU, projected from a 200-product test (54 s) | about 3.2 hours, so it goes to Colab | about 132 MB |
| bge-base-en-v1.5 | Colab GPU (Tesla T4), from the notebook's `.json` | **295.5 s (4.9 min)** | 132 MB |

Token lengths (bge-small tokenizer, full catalog): mean 105 tokens, 95th percentile 163, **99.98% of the texts fit within 256 tokens** (7 products are cut).
The bge-base file has exactly the same token statistics as the laptop run, which confirms the Colab text is identical to the project's.
The two encoding times are on different hardware (laptop CPU vs a GPU) and must not be compared as model speeds.
Searching one query (encoding the query plus the exact search) takes about 30 to 48 ms for bge-small and about 72 ms for bge-base on the laptop CPU with the prefix (run-to-run variation is large).
The description-length sweep (0 / 50 / 100 / 200 words) has not been run; every value needs a full re-encoding of about 35 minutes for bge-small.

### Paired comparison, dense (prefix chosen on train folds) minus BM25
Per query, over 479 scorable queries, paired bootstrap 95% interval.

| model | metric | mean diff | 95% CI | improved | worse | same |
|---|---|---|---|---|---|---|
| bge-small | capped Recall@500 | -0.0252 | [-0.0409, -0.0087] | 31.5% | 60.3% | 8.1% |
| bge-small | NDCG@10 | +0.0082 | [-0.0109, +0.0277] | 36.7% | 38.6% | 24.6% |
| bge-base | capped Recall@500 | -0.0079 | [-0.0237, +0.0085] | 37.0% | 52.4% | 10.6% |
| bge-base | NDCG@10 | +0.0143 | [-0.0046, +0.0334] | 40.5% | 35.7% | 23.8% |

### Paired comparison, bge-base minus bge-small
Same method; both with their prefix chosen on the train folds (on in all folds).

| metric | mean diff | 95% CI | improved | worse | same |
|---|---|---|---|---|---|
| capped Recall@500 | +0.0173 | [+0.0089, +0.0259] | 53.9% | 35.1% | 11.1% |
| NDCG@10 | +0.0061 | [-0.0062, +0.0186] | 39.0% | 34.4% | 26.5% |

**Is bge-base clearly better?** On **recall, yes**: the interval is above zero (+1.7 points of capped Recall@500, better on 54% of queries and worse on 35%). On **NDCG@10, not clearly**: +0.006 with an interval that includes zero. Against BM25, bge-base is no longer clearly worse at recall (interval includes zero) and is still not clearly different on NDCG@10.
The price: twice the vector storage (132 MB vs 66 MB) and about 2.4 times the query encoding time on the laptop CPU; encoding the catalog needs a GPU or about 3 hours on the laptop.

### Overlap: who finds the relevant products in their top 500
For every relevant product (a = dense, b = BM25), is it in dense's top 500, BM25's, both, or neither?

| relevant | dense only | both | BM25 only | neither |
|---|---|---|---|---|
| Exact + Partial, all products pooled | 18,617 (10.9%) | 64,356 (37.6%) | 22,808 (13.3%) | 65,373 (38.2%) |
| Exact + Partial, average per query | 9.3% | 60.4% | 11.9% | 18.4% |
| Exact only, all products pooled | 2,117 (8.3%) | 16,851 (66.1%) | 2,571 (10.1%) | 3,940 (15.5%) |
| Exact only, average per query | 5.6% | 79.0% | 7.0% | 8.4% |

Same table for **bge-base**:

| relevant | dense only | both | BM25 only | neither |
|---|---|---|---|---|
| Exact + Partial, all products pooled | 19,563 (11.4%) | 64,672 (37.8%) | 22,492 (13.1%) | 64,427 (37.6%) |
| Exact + Partial, average per query | 9.8% | 61.6% | 10.6% | 18.0% |
| Exact only, all products pooled | 2,359 (9.3%) | 17,119 (67.2%) | 2,303 (9.0%) | 3,698 (14.5%) |
| Exact only, average per query | 6.6% | 80.4% | 5.5% | 7.4% |

With bge-base the pair reaches 82.0% of the relevant products per query (bge-small: 81.6%), and 92.5% for Exact only (91.6%). The larger model finds a few more products BM25 misses, but the gain from combining is almost the same.
(The pooled rows are dominated by queries with thousands of relevant products; the per-query rows count every query once.)

### What it means
- **A draw on average, but not the same queries.** NDCG@10 is 0.739 vs 0.731, a difference well inside the noise (the interval includes zero). Dense is better on 37% of queries and worse on 39%.
- **Dense is worse at recall.** It finds fewer relevant products in its top 500 (capped recall 0.764 vs 0.789; per query it is worse on 60% of queries and the interval excludes zero). This alone does not decide the shortlist: the shortlist will be the hybrid (BM25 + dense), so what matters is what the two find together (the union below, 81.6% per query for bge-small), and its size is chosen by oracle NDCG@10 on the hybrid list in Stage 3.
- **They find different products, so they complement each other.** Per query, BM25 alone reaches 72.3% of the relevant products and dense alone 69.7%, but together they reach **81.6%** (91.6% for Exact only). About 9% of the relevant products are found only by dense and about 12% only by BM25. This is the reason to combine them (RRF, Stage 3).
- **Dense fixed the store-name failure and only partly the vague-query one.** For "wayfair coffee table" it returns coffee tables instead of store-brand items. For "oriental vanity" it got the product type but not the style (see the note below). It **loses on brand and model names and exact attributes**; examples are in `notebooks/03_dense_examples.ipynb`.
- **The prefix helps bge-small clearly, and bge-base only slightly.** Paired bootstrap 95% interval, per query, prefix on minus off:

| model | metric | mean diff | 95% CI | improved | worse | same |
|---|---|---|---|---|---|---|
| bge-small | capped Recall@500 | +0.0107 | [+0.0064, +0.0151] | 52.2% | 28.6% | 19.2% |
| bge-small | NDCG@10 | +0.0157 | [+0.0062, +0.0255] | 38.8% | 29.6% | 31.5% |
| bge-base | capped Recall@500 | +0.0021 | [-0.0039, +0.0077] | 44.1% | 36.3% | 19.6% |
| bge-base | NDCG@10 | +0.0107 | [+0.0011, +0.0205] | 37.6% | 34.0% | 28.4% |

  For bge-small both intervals are above zero. For bge-base the recall gap is +0.002 and its interval includes zero (no evidence of a difference); NDCG@10 is above zero but only just (lower end +0.001). The prefix stays on because it was chosen on the training queries in every fold and never hurts on average, but for bge-base it is a small effect.
- **Caveat on fairness:** unjudged products count as misses. Dense returns somewhat more of them than BM25 (16.8% of its top 10 vs 12.8%; 61% of its top 500 vs 51%), so its scores are probably under-counted a little more than BM25's. The net effect is unknown.
- **bge-base:** see the comparison above. Clearly better than bge-small on recall, not clearly better on NDCG@10, and about the same as BM25 within noise.

### Note on "oriental vanity"
Dense returned plain vanities (product type right, style ignored); the 0.93 NDCG@10 is helped by the annotators labeling plain vanities as relevant (Partial). It shows dense got the product type right, not that it understood "oriental".

## Hybrid retrieval, BM25 + dense with RRF (Stage 3)

Setup: Reciprocal Rank Fusion of the BM25 list and the dense list (`docs/learn/rrf.md`), both input lists 1000 deep, fused list cut to 1000, ties by product id.
Same 5 folds, relevant = Exact or Partial. The **primary metric is capped Recall@500** (a pre-registered decision, `docs/decisions.md`); NDCG@10 and oracle NDCG@10 are secondary and decided nothing.
`k` and the dense weight are chosen per fold on the training queries only, by capped Recall@500, from k in {10, 30, 60, 100} x weight in {0.5, 0.75, 1, 1.5, 2}.
Dense inputs use the query prefix, as chosen in Stage 2. Reproduce: `uv run python scripts/run_hybrid.py`.

| system | capped Recall@500 | Recall@500 | NDCG@10 |
|---|---|---|---|
| BM25 (`configs/bm25.yaml`) | 0.789 ± 0.017 | 0.723 ± 0.021 | 0.731 ± 0.035 |
| bge-small alone | 0.764 ± 0.026 | 0.697 ± 0.034 | 0.739 ± 0.025 |
| **hybrid, BM25 + bge-small** | **0.823 ± 0.017** | 0.755 ± 0.025 | 0.768 ± 0.038 |
| bge-base alone | 0.781 ± 0.020 | 0.714 ± 0.028 | 0.745 ± 0.026 |
| hybrid, BM25 + bge-base | 0.826 ± 0.014 | 0.758 ± 0.023 | 0.777 ± 0.031 |

Settings chosen per fold (k, dense weight): bge-small (100, 0.75) in all 5 folds; bge-base (100, 1.0) in 4 folds and (100, 0.75) in 1.
**The best k was the largest value in the grid in every fold**, so a larger k may do slightly better; it was not tested, because the grid was fixed in advance.

### Paired comparisons (per query, all queries, 95% bootstrap interval)
| comparison | metric | mean diff | 95% CI | improved | worse | same |
|---|---|---|---|---|---|---|
| bge-small hybrid minus BM25 | capped Recall@500 | +0.0334 | [+0.0243, +0.0433] | 50.3% | 25.1% | 24.6% |
| bge-small hybrid minus BM25 | NDCG@10 | +0.0374 | [+0.0254, +0.0499] | 43.2% | 24.8% | 31.9% |
| bge-small hybrid minus bge-small alone | capped Recall@500 | +0.0586 | [+0.0485, +0.0688] | 70.6% | 17.3% | 12.1% |
| bge-small hybrid minus bge-small alone | NDCG@10 | +0.0292 | [+0.0150, +0.0433] | 45.9% | 25.7% | 28.4% |
| bge-base hybrid minus BM25 | capped Recall@500 | +0.0366 | [+0.0266, +0.0472] | 52.4% | 26.7% | 20.9% |
| bge-base hybrid minus BM25 | NDCG@10 | +0.0462 | [+0.0327, +0.0601] | 46.3% | 21.5% | 32.2% |
| bge-base hybrid minus bge-base alone | capped Recall@500 | +0.0445 | [+0.0357, +0.0531] | 67.0% | 18.8% | 14.2% |
| bge-base hybrid minus bge-base alone | NDCG@10 | +0.0319 | [+0.0195, +0.0440] | 45.3% | 26.3% | 28.4% |
| **bge-base hybrid minus bge-small hybrid** | **capped Recall@500** | **+0.0032** | **[-0.0016, +0.0077]** | 39.5% | 31.3% | 29.2% |
| bge-base hybrid minus bge-small hybrid | NDCG@10 (secondary) | +0.0088 | [+0.0007, +0.0170] | 33.4% | 26.7% | 39.9% |

### Which dense model? Decided by the pre-registered rule
Rule (written to `docs/decisions.md` before the run): keep bge-base only if the capped Recall@500 interval against the bge-small hybrid is above zero **and** the mean gain is at least 0.01.
Result: interval [-0.0016, +0.0077] includes zero and the mean gain is +0.0032, below 0.01. **Both conditions fail, so the hybrid uses bge-small.** (The secondary NDCG@10 gain of +0.009 has an interval that barely clears zero; it is not used for the decision.)

### Shortlist size on the hybrid list (bge-small, per-fold tuned settings)
| k | Recall@k | Exact-only Recall@k | oracle NDCG@10 | BM25 alone: Recall@k / Exact-only / oracle |
|---|---|---|---|---|
| 10 | n/a | n/a | 0.806 ± 0.035 | n/a / n/a / 0.777 |
| 20 | n/a | n/a | 0.884 ± 0.031 | n/a / n/a / 0.864 |
| 50 | 0.258 ± 0.024 | 0.552 ± 0.030 | 0.934 ± 0.019 | 0.248 / 0.531 / 0.919 |
| 100 | 0.405 ± 0.020 | 0.689 ± 0.031 | 0.954 ± 0.015 | 0.386 / 0.660 / 0.942 |
| 200 | 0.570 ± 0.020 | 0.796 ± 0.029 | 0.967 ± 0.010 | 0.542 / 0.774 / 0.958 |
| 300 | 0.656 ± 0.021 | 0.842 ± 0.025 | 0.971 ± 0.010 | 0.628 / 0.818 / 0.962 |
| 500 | 0.755 ± 0.025 | 0.891 ± 0.024 | 0.979 ± 0.008 | 0.723 / 0.860 / 0.968 |
| 1000 | 0.863 ± 0.026 | 0.936 ± 0.029 | 0.984 ± 0.006 | 0.835 / 0.909 / 0.979 |

(The bge-base hybrid is within about one point of these at every k: oracle NDCG@10 0.957 at 100, 0.967 at 200, 0.986 at 1000.)

**Where the oracle ceiling flattens:** around k = 100 to 200 (0.954 to 0.967); from 200 to 1000 it adds 1.7 points in all (0.967 to 0.984), against 2.1 points for BM25 over the same range (0.958 to 0.979). The hybrid ceiling is 0.5 to 3 points above BM25's at every k (3 points at k = 10, 0.5 at k = 1000). Recall keeps rising: Exact + Partial still gains about 11 points from 500 to 1000 (0.755 to 0.863), as with BM25.
Caveat as before: deeper ranks hold more unjudged products (counted as 0), so the ceiling past about 200 is probably underestimated.

### What it means
- **The hybrid is clearly better than either input on the primary metric:** +0.033 capped Recall@500 over BM25 and +0.059 over dense alone, with intervals well above zero. NDCG@10 (secondary) also gains, +0.037 over BM25.
- **It is not better on every query.** On capped Recall@500 it is worse than BM25 on 25% of queries and worse than dense alone on 17%. In `notebooks/05_hybrid_examples.ipynb`, over 465 queries with 50+ labels, the hybrid is more than 0.1 NDCG@10 below the better of its two inputs on 77 queries. The extreme case is "oriental vanity": BM25 0.000, dense 0.931, hybrid 0.000, because the rugs BM25 likes are also somewhere in dense's list while dense's vanities are far down BM25's.
- **The larger dense model adds little once BM25 is in the mix:** +0.003 capped recall (within noise), against +0.017 when comparing the models alone. In Stage 2 the two models also reached almost the same share of relevant products together with BM25 (82.0% vs 81.6% per query).
- **Shortlist size:** fixed by the rule below (500).

### Shortlist size by the pre-registered rule
Rule (in `docs/decisions.md` before it was applied): the smallest k whose hybrid oracle NDCG@10 is within 0.01 of the oracle at k = 1000, on the grid k = 10, 20, 50, 100, 200, 300, 500, 1000.
Oracle at k = 1000: 0.9843 (bge-small hybrid, `configs/hybrid.yaml` settings).

| k | 10 | 20 | 50 | 100 | 200 | 300 | 500 | 1000 |
|---|---|---|---|---|---|---|---|---|
| gap to k = 1000 | 0.178 | 0.100 | 0.050 | 0.030 | 0.018 | **0.0135** | **0.0054** | 0 |

**Shortlist size = 500**: 300 is still 0.0135 below the k = 1000 ceiling (outside the 0.01 tolerance), 500 is 0.0054 below (inside). The bge-base hybrid gives the same answer (gap 0.014 at 300, 0.008 at 500).
The rule only looks at the grid above; a size between 300 and 500 was not evaluated. The ceiling at depth is probably underestimated (unjudged products count as 0).

### Post-hoc, not pre-registered: RRF k = 150, 200, 300
Added after seeing the results above, because the best k was the largest in the pre-registered grid (100) in every fold. The grid is extended to k in {10, 30, 60, 100, 150, 200, 300} x the same five dense weights, tuned per fold by capped Recall@500 as before (bge-small hybrid; `scripts/run_hybrid_posthoc.py`). This is a lead, not a clean test. It changes no decision and not `configs/hybrid.yaml`.

| system | capped Recall@500 | Recall@500 | NDCG@10 |
|---|---|---|---|
| BM25 | 0.789 ± 0.017 | 0.723 ± 0.021 | 0.731 ± 0.035 |
| hybrid, pre-registered grid (k up to 100) | 0.823 ± 0.017 | 0.755 ± 0.025 | 0.768 ± 0.038 |
| hybrid, extended grid (k up to 300), post-hoc | 0.824 ± 0.017 | 0.756 ± 0.025 | 0.767 ± 0.039 |

- **Paired, extended minus pre-registered:** capped Recall@500 +0.0009, 95% interval [-0.0007, +0.0025] (better on 28.6% of queries, worse on 23.4%, same on 48.0%); NDCG@10 -0.0011, [-0.0031, +0.0008]. No evidence that a larger k helps.
- **The surface is flat.** With dense weight 0.75, the mean capped Recall@500 over all queries goes 0.8215 (k = 10), 0.8223 (60), 0.8228 (100), 0.8230 (150), 0.8233 (200), 0.8238 (300): a rise of 0.002 over the whole range. Weight matters more (0.75 is best; 2.0 is about 0.01 lower), but not much.
- The extended grid picks k = 300 in all 5 folds, again the edge of the grid, but the gain is far inside the noise. The shortlist rule on the post-hoc hybrid also gives 500 (oracle 0.971 at 300, 0.978 at 500, 0.984 at 1000).

### Can the ranker fix "oriental vanity"? Relevant products inside the hybrid shortlist
The query has 1,148 labeled products: **0 Exact, 757 Partial**, 391 Irrelevant; 753 of the 757 relevant products have "vanity" in their name. Count of relevant products (in brackets: with "vanity" in the name) inside the top k of each list, hybrid with `configs/hybrid.yaml` (`scripts/check_query_shortlist.py`):

| k | BM25 | dense | hybrid | oracle NDCG@10 of the hybrid top k |
|---|---|---|---|---|
| 10 | 0 (0) | 9 (9) | 0 (0) | 0.000 |
| 50 | 2 (0) | 44 (44) | 12 (10) | 1.000 |
| 100 | 2 (0) | 82 (82) | 27 (25) | 1.000 |
| 200 | 5 (1) | 156 (156) | 73 (71) | 1.000 |
| 300 | 45 (41) | 222 (222) | 115 (112) | 1.000 |
| 500 | 164 (160) | 348 (348) | **230 (226)** | 1.000 |
| 1000 | 568 (564) | 584 (583) | 570 (566) | 1.000 |

- **Yes, a good ranker could fix it.** The hybrid's top 500 holds 230 of the 757 relevant products (30%), and a perfect ranker already reaches NDCG@10 = 1.000 from k = 50 on, because 12 relevant products are there and no Exact products exist to compete with (all relevant are Partial, which is why an all-Partial top 10 scores 1.000).
- **What the ranker must do:** pick vanities out of a 500-product list where the other 270 are not relevant or not judged (what they are was not inspected; the hybrid top 10 is all oriental rugs). The oracle shows the products are there, not that a real ranker can find them.
- **For this query the hybrid shortlist is worse than dense's own:** 230 relevant in its top 500 against 348 for dense alone (BM25: 164). The hybrid pulled rugs in from BM25's list and pushed vanities out; at k = 1000 the three are about equal (570, 584, 568).
- The first relevant product enters the hybrid list somewhere between ranks 11 and 50.


## Learning to rank, LambdaMART (Stage 5)

> **Later check:** with the unlabeled products filled in by a judge, the gain over RRF shrinks to +0.0037 and is **unproven**. See "Filled labels" at the end.

Run: `uv run python scripts/train_ranker.py` (full run, run by the user in their own terminal; output in `data/ranker/`, gitignored). Rules and settings were recorded in `docs/decisions.md` before the first run. LightGBM `LGBMRanker`, objective `lambdarank`, **`label_gain = [0, 1, 2]`** (confirmed from the saved model parameters: `[0, 1, 2]`), 13 features, trained on the 240,000-row hybrid shortlist (480 queries x top 500 of the `configs/hybrid.yaml` hybrid). 5-fold split by query, 96 test queries per fold. Per fold: 20% of the training queries held back as validation, 12 settings x 2 variants, at most 500 trees, early stopping after 50 trees without improvement; no refit on the full training set. Variant A: unjudged = 0. Variant B: trained on judged rows only. Both are validated and scored on all 500 rows with unjudged = 0. The variant with the higher validation NDCG@10 is "the ranker" of that fold.

### NDCG@10 (mean ± std over the 5 test folds)

| system | NDCG@10 |
|---|---|
| RRF order (the hybrid) | 0.768 ± 0.038 |
| BM25 score order | 0.731 ± 0.035 |
| dense score order | 0.739 ± 0.025 |
| ranker, variant A (unjudged = 0) | 0.789 ± 0.025 |
| ranker, variant B (judged rows only) | 0.764 ± 0.029 |
| **ranker, variant chosen on validation** | **0.789 ± 0.025** |

Variant A had the higher validation NDCG@10 in all 5 folds (by 0.021 to 0.042), so the chosen ranker is variant A everywhere. Settings chosen (folds 1 to 5): learning rate 0.1 in all; leaves 15, 31, 7, 15, 31; minimum rows per leaf 100, 100, 20, 100, 100; best tree 87, 105, 122, 97, 31.

### Paired comparisons (per query, all 480 queries, 10,000 bootstrap resamples, 95% interval; second minus first)

| comparison | mean diff | 95% interval | improved | worse | same |
|---|---|---|---|---|---|
| ranker (chosen) minus RRF order | **+0.0215** | **[+0.0104, +0.0327]** | 36.7% | 24.6% | 38.6% |
| variant A minus RRF order | +0.0215 | [+0.0104, +0.0327] | 36.7% | 24.6% | 38.6% |
| variant B minus RRF order | -0.0041 | [-0.0137, +0.0053] | 23.6% | 24.2% | 52.2% |
| variant B minus variant A | -0.0255 | [-0.0365, -0.0148] | 23.8% | 38.8% | 37.4% |
| ranker (chosen) minus dense score order | +0.0507 | [+0.0368, +0.0645] | 49.1% | 20.5% | 30.5% |
| ranker (chosen) minus BM25 score order | +0.0579 | [+0.0431, +0.0729] | 48.0% | 20.0% | 31.9% |

### Decision by the pre-registered rule: ADOPT
The interval's lower end (+0.0104) is above zero and the mean gain (+0.0215) is at least 0.01. The ranker replaces the RRF order. (The "chosen" and variant A rows are identical because A was chosen in every fold.)

### What it means
- **The gain is real but modest.** +0.02 NDCG@10 on average, and it is not uniform: better on 36.7% of queries, worse on 24.6%, equal on 38.6%. The biggest losses are large (e.g. "desk for kids" 1.000 to 0.351); see the loss analysis below.
- **Variant B (judged rows only) does not beat the hybrid** (-0.0041, interval includes zero) and is clearly worse than A. B's early stopping picks tree 1 to 9 in every fold; its validation score falls while its training score stays high. A likely reason (not tested): B never sees an unjudged product, but 57% of the shortlist is unjudged and the metric counts those as 0.
- **The metric counts unjudged products as 0 everywhere in this project.** Variant A is trained with the same convention. We did not test how much of the gain comes from learning to prefer products that tend to get judged; the labeled pool in WANDS came from earlier retrieval systems.
- **Curves** (notebook 06, one line per fold): variant A's validation NDCG@10 rises over the first trees (tree 1 to stopping point: +0.014, +0.069, +0.034, +0.031, +0.016 in folds 1 to 5) and then goes flat or drifts down while training NDCG@10 keeps rising. The curves are LightGBM's own NDCG@10, which scores a query with no relevant product as 1.0 (our reported numbers skip such queries), so they show shape, not the same levels as the tables.
- The shortlist config was picked on all queries (see `docs/decisions.md`), a mild leak that affects the RRF order and the ranker alike.

### Feature importance (LightGBM gain, share of the total, mean over the 5 folds, chosen model)

| feature | share |
|---|---|
| rrf_position | 0.638 |
| rrf_score | 0.100 |
| name_overlap | 0.090 |
| dense_gap | 0.065 |
| bm25_rel | 0.022 |
| bm25_score | 0.021 |
| dense_score | 0.016 |
| dense_rank | 0.016 |
| rating_count | 0.010 |
| text_overlap | 0.008 |
| bm25_rank | 0.006 |
| phrase_in_name | 0.005 |
| average_rating | 0.001 |

### Ablation: retrain without one feature group (each fold's chosen variant and settings, not re-tuned)

| group removed | NDCG@10 | change vs full ranker | 95% interval of the paired change |
|---|---|---|---|
| none (full ranker) | 0.789 | | |
| BM25 (3 features) | 0.790 ± 0.026 | +0.0006 | [-0.0051, +0.0065] |
| dense (3) | 0.779 ± 0.036 | **-0.0102** | [-0.0190, -0.0018] |
| RRF (2) | 0.795 ± 0.026 | +0.0054 | [+0.0000, +0.0110] |
| ratings (2) | 0.787 ± 0.026 | -0.0027 | [-0.0085, +0.0034] |
| text overlap (3) | 0.767 ± 0.032 | **-0.0228** | [-0.0338, -0.0118] |

- **Only two groups have a detectable effect:** text overlap (-0.0228) and dense (-0.0102). BM25 and ratings have intervals that include zero; the RRF interval touches zero from above (removing it did not hurt, and may help slightly).
- **Importance versus ablation (why RRF has 64% of the gain but removing it costs nothing).** Gain importance counts how much the trees *use* a feature. The ablation counts how much information the model *loses* when a whole group is gone. `rrf_position` and `rrf_score` are computed from the BM25 rank and the dense rank (`searchit/features.py`), and those two ranks stay in the model when the RRF group is removed, so the trees can rebuild the same signal. The trees use RRF heavily because it is a convenient summary, not because it is unique. **The ablation is the measure of unique information:** it shows what a group adds that the others cannot supply. The same logic works the other way: removing the BM25 group costs nothing partly because the RRF features still carry BM25's rank; the dense group does cost (-0.0102), because RRF carries only a blend of it. Correlated groups hide each other, so "no drop" means *replaceable*, not *useless*. (That the trees actually rebuild RRF from the two ranks was not tested; the unchanged score is consistent with it.)
- Ratings are missing for 22% of products (NaN, not 0); removing them changes NDCG@10 by -0.0027, within noise.

### "oriental vanity" after the ranker (notebook 06)
- NDCG@10 **0.000 to 0.849**. Hybrid top 10: nine Irrelevant rugs and one not-judged product. Ranker top 10: eight vanities (Partial), one Irrelevant rug, one not-judged product. This query has no Exact products, so an all-Partial top 10 is the best possible.
- **The vanities moved above the rugs.** Among the 226 relevant vanities and 212 rugs in the 500-product shortlist: share of (vanity, rug) pairs with the vanity ranked higher 0.311 to **0.946**; vanities in the top 100: 25 to 86; median vanity rank 301 to 135; median rug rank 188 to 386.
- **Not fully fixed:** 140 of the 226 relevant vanities are still outside the top 100.
- The query was in the test set of its fold, so the ranker never saw it in training. In this shortlist, products with "vanity" in the name have a median dense rank of about 155 and a median BM25 rank of about 565; for the rugs it is about 900 and 108. The result is consistent with the ranker leaning toward dense here; not tested.
- One query shows that the mechanism can work, not how often. Over all 465 test queries with at least 50 labels, the ranker is better on 175, worse on 113 and about equal on 177; this query adds about 0.002 to the mean gain.

### Loss analysis: the five queries where the ranker lost most (notebook 06, sections 11 and 12)
Chosen by loss alone, out of all 479 queries that have a score (the same set as the adoption rule), so they show how the ranker fails, not how it usually behaves. For each query we compared the products that moved into the hybrid's top 10 with those that dropped out, and re-ran the ranker with one feature set to its median for that query to see which feature drove the move (a single-query diagnosis, not a measure of importance).

| query | labels | hybrid | ranker | diagnosis |
|---|---|---|---|---|
| desk for kids | 1,385 | 1.000 | 0.351 | The ranker rewarded the literal word "for": five very long names containing "for" (not judged) have `name_overlap` 1.0 (1% of the shortlist), against 0.67 for the hybrid's ten Exact products. Median `name_overlap` restores 1.000. |
| gold | 274 | 0.905 | 0.476 | Unexplained. All ten picks come from hybrid positions 273 to 363, outside dense's top 1000; 5 Exact, 5 not judged. Median `name_overlap` restores 1.000. Rows with `dense_rank` 1001 have a mean label of 0.15 (0.51 for the rest), so it is not a general learned rule. |
| pictures to hang over fireplace | 3 | 0.765 | 0.370 | Mostly the metric: only 3 judged products (all Partial). Six unjudged products moved in (three of them ranked 1st, 2nd and 4th by dense), one judged product sank from rank 2 to 10. Median `dense_rank` recovers +0.301. |
| palram harmony greenhouses | 122 | 0.915 | 0.587 | A real mistake: four judged-Irrelevant accessories (plant hangers, shelf kit, anchor kit, shelving) moved in from hybrid positions 11 to 18. Median `bm25_score` recovers +0.335. |
| desk for kids tjat ate 10 year old | 41 | 0.934 | 0.633 | Four unjudged products replaced four Exact ones; no single feature explains it (best single-feature test: +0.158, `rrf_position`). |

- **Three of the five (desk for kids, fireplace, the misspelled desk query) are mostly unjudged products displacing judged ones.** The metric counts them as 0, but they are unknown, not proven bad. One is a real error (greenhouses); one is unexplained (gold).
- **Possible weakness in a feature, not acted on:** `name_overlap` counts stop words such as "for" (the tokenizer keeps them). Changing it now would mean choosing a feature after seeing the test losses; it would need a new pre-registered run.

### Check, report only: what do products outside dense's top 1000 get? ("gold")
Asked after the loss analysis. No feature was changed because of it.
- **`dense_rank`** is a real rank only for the 1,000 products the dense list returns. Every other product in the shortlist gets the placeholder **1001** (same for `bm25_rank`). The trees see 1001 as a large number; they cannot tell "just outside" from "far outside".
- **`dense_score` and `dense_gap`** are *real* for every product: the cosine is computed against all 42,994 vectors, not only the top 1000. For "gold", 117 of the 500 shortlist rows are outside dense's top 1000: their cosine is 0.426 to 0.520 (median 0.493), against 0.520 to 0.670 (median 0.560) inside, and `dense_gap` is 0.150 to 0.244 (inside 0.000 to 0.150). For this query the cut is clean: the best outside product has the same cosine as the worst inside one.
- **Across all queries**, 16% of shortlist rows (38,446) are outside dense's top 1000; their median cosine is 0.578 against 0.678 inside, but the ranges overlap (outside up to 0.755, inside down to 0.442), so for some queries the placeholder 1001 hides a high cosine. Among judged rows the Exact share is 6.1% outside against 20.7% inside, which is why the placeholder looks like a bad sign to the trees.
- **"gold" runs the other way:** among its judged shortlist rows, 49 of 50 outside dense's top 1000 are Exact (98%), against 122 of 129 (95%) inside. The ranker's ten picks were 5 Exact and 5 not judged, so this loss, like three of the other four, is partly unjudged products counting as 0, not proven bad products. (The loss analysis called "gold" unexplained; the cause of the move, `name_overlap`, still stands.)

## Ranker v2 (stop words ignored, `query_length` added): NOT adopted

Run: `uv run python scripts/train_ranker.py --version v2` (run by the user; output in `data/ranker_v2/`). Rules in `docs/decisions.md`, including two amendments recorded before the run.

| comparison (second minus first), NDCG@10 | queries | mean diff | 95% interval | improved | worse | same |
|---|---|---|---|---|---|---|
| **v2 minus v1 (decides)** | 480 | **+0.0027** | **[-0.0042, +0.0100]** | 27.6% | 27.8% | 44.7% |
| with a stop word (information only) | 61 | +0.0019 | [-0.0262, +0.0342] | 29.5% | 39.3% | 31.1% |
| without (information only) | 419 | +0.0029 | [-0.0037, +0.0098] | 27.3% | 26.1% | 46.7% |

- **Decision: v1 stays.** The interval includes zero.
- For reference only: v2 scores 0.792 ± 0.027 and is +0.0242 [+0.0147, +0.0342] over the RRF order (v1: 0.789, +0.0215). v2's variant A won in all 5 folds; variant B again does not beat RRF (-0.0015).
- **The ablation changed between v1 and v2.** In v2, removing RRF (-0.0114) or BM25 (-0.0098) does lower NDCG@10, with intervals below zero; in v1 it did not. The v1 reading "RRF can be rebuilt, so it is replaceable" therefore does not hold for every trained model: single-group ablation results here are not stable across retraining.

### The five v1 loss queries with v2 (information only)

| query | RRF | v1 | v2 | v2 top 10 |
|---|---|---|---|---|
| desk for kids | 1.000 | 0.351 | 1.000 | 10 Exact |
| gold | 0.905 | 0.476 | 0.922 | 9 Exact, 1 not judged |
| pictures to hang over fireplace | 0.765 | 0.370 | 0.704 | 2 Partial, 8 not judged |
| palram harmony greenhouses | 0.915 | 0.587 | 0.915 | 9 Partial, 1 Irrelevant |
| desk for kids tjat ate 10 year old | 0.934 | 0.633 | 0.649 | 5 Exact, 5 not judged |

All five score higher under v2 than under v1 (four by a lot, one by a little), yet v2 is not better overall. These queries were picked *because* v1 did badly on them, so some recovery is expected from any retrained model. "gold" and "palram harmony greenhouses" contain no stop word, so their text features did not change for that reason; their recovery comes from the retrained trees.

## LLM judge: practice pairs (Qwen3-14B 4-bit)

These 100 pairs are for tuning the prompt. The 0.6 bar applies to the 200 exam pairs, not to these.

| Prompt | Version | Kappa | Same answer | Judge minus human | Unreadable |
|---|---|---|---|---|---|
| v1 | `ba6ef95f7535` | 0.500 | 63 / 100 | +0.380 | 0 |
| v2 | `513103db60c2` | 0.516 | 64 / 100 | +0.260 | 0 |
| v3 | `467bbf79bb88` | 0.499 | 63 / 100 | +0.310 | 0 |
| v4 | `cb8a2607146e` | **0.678** | 76 / 100 | +0.040 | 0 |

v1 by label (rows human, columns judge):

| | Exact | Partial | Irrelevant |
|---|---|---|---|
| Exact | 31 | 3 | 0 |
| Partial | 14 | 19 | 0 |
| Irrelevant | 7 | 13 | 13 |

**What we found.** The judge is generous: 34 answers are higher than the human's and 3 are lower.

- **Shared word taken as a match.** An item with the same word, brand or theme (a chair mat for a carpet query) gets Partial or Exact.
- **Names ignored.** A brand or collection in the query that the product text never shows still gets Exact.
- **A few human labels look doubtful** (a 5-drawer dresser marked Irrelevant for "storage dresser"), but this explains little of the gap; see "Why the score is stuck" below.

**What changed in v2** (version `513103db60c2`): a four-step "How to decide" list above the pair, with made-up examples. It is the second of at most five versions.

**v2 result.** Kappa rose by 0.016, which is within chance on 100 pairs. It fixed several brand-name and licensed-product mistakes but became too literal: a crib bedding set lost "Exact" for "infant girl crib bedding" because the text does not say "infant". Chair mats were still "Partial" for a carpet query.

**What changed in v3** (`467bbf79bb88`): step 2 now asks whether a shopper would accept the product as that kind of thing; ordinary describing words no longer need to appear in the text.

### Why the score is stuck (after v3)

Of the 100 pairs, 56 were right with all three prompts, 15 changed between prompts, and **29 were wrong every time**. For each of the 29 we looked at how humans labeled other products of the same class for the same query: in 22 cases the human label is the more common one there, in 4 the judge's is, and 3 have too few to tell. So the human labels are mostly consistent and the judge follows a different rule:

- **Related is not Partial (17 pairs, human says Irrelevant).** For "carpet 5x6" the judge calls a chair mat Partial; humans marked all 27 other chair mats Irrelevant.
- **An unmatched name rules out Exact (10 pairs, human says Partial, judge says Exact).** For "annex dresser", 322 of the 323 other dressers are Partial.
- The other 2 are Exact products the judge called Partial.

**What changed in v4** (`cb8a2607146e`): the judge writes three short notes before the label (what is asked for, what the product is, which names are not shown). Step 2 goes back to the v2 wording, because v3's "would a shopper accept it" test found fewer Irrelevant products (12 against 16).

### v4 result: notes before the label

v4 by label (rows human, columns judge):

| | Exact | Partial | Irrelevant |
|---|---|---|---|
| Exact | 26 | 6 | 2 |
| Partial | 5 | 26 | 2 |
| Irrelevant | 2 | 7 | 24 |

- **Kappa 0.678**, 95% interval [0.53, 0.80] (resampling the 86 practice queries). Against v2, the best earlier prompt: +0.162, interval [+0.03, +0.30].
- **Of the 29 pairs that were always wrong, 15 are now right:** 9 of the 17 "related is not Partial" pairs and 6 of the 10 "unmatched name" pairs.
- **The kindness is almost gone:** +0.040, was +0.260 to +0.380. 13 answers are now too high and 11 too low.
- **The cost:** 5 of the 56 pairs that were always right are now wrong, and correct Exact answers fell to 26 (27 to 31 before).
- **The notes are not always right.** One "lowes tile" pair lists "lowes" as missing and the other does not. In the rug set pair the listed name comes from the product, not the query, so that label is right for a wrong reason.
- **What caused it.** The four rules reuse v2 and v3 wording, which had not fixed these pairs. The notes and the three filled-in examples are new, but they came together, so we cannot separate them.
- **Caution.** This prompt was tuned on these same pairs, so the exam score may well be lower.

### Backup judge: Claude Haiku 5.5 on the same 100 pairs

| Judge (prompt v4) | Kappa | 95% interval | Same answer | Judge minus human | Unreadable |
|---|---|---|---|---|---|
| Qwen3-14B 4-bit | 0.678 | [0.53, 0.80] | 76 / 100 | +0.040 | 0 |
| Claude Haiku 5.5 | **0.737** | [0.60, 0.85] | 80 / 100 | +0.070 | 0 |

Haiku by label (rows human, columns judge):

| | Exact | Partial | Irrelevant |
|---|---|---|---|
| Exact | 29 | 4 | 1 |
| Partial | 4 | 27 | 2 |
| Irrelevant | 2 | 7 | 24 |

- **Haiku takes the exam**, by the rule fixed in advance: the higher practice kappa wins.
- **The lead is not proven.** Haiku minus Qwen is +0.059, interval [-0.04, +0.17]. Only Haiku was right on 11 pairs, only Qwen on 7, both on 69, neither on 13.
- **Not the same conditions.** Haiku read all 100 pairs in one message; Qwen read one pair at a time. The prompt was tuned on Qwen's mistakes, not Haiku's.

### Third candidate: Claude Sonnet 5.6 on the same 100 pairs

Kappa **0.749** (95% interval [0.63, 0.85]), same answer 80 / 100, judge minus human +0.060, no unreadable answers.

| | Exact | Partial | Irrelevant |
|---|---|---|---|
| Exact | 29 | 5 | 0 |
| Partial | 4 | 26 | 3 |
| Irrelevant | 2 | 6 | 25 |

- **Sonnet takes the exam**, by the rule fixed before this run: the highest practice kappa of the three wins.
- **It is level with Haiku in practice.** Sonnet minus Haiku is +0.012, interval [-0.06, +0.10]; against Qwen +0.071, interval [-0.04, +0.20]. Sonnet and Haiku gave the same label on 94 of 100 pairs.
- All three judges miss 11 of the 100 pairs.

### Can the prompt be better for Claude? (v5)

**What the Haiku mistakes show.** In several of its 20 practice misses, the note "asked for" had been bent towards the product: for "merlyn 6" it wrote "Merlyn 6 light chandelier" because the product was a chandelier. That is a general weakness, not one odd pair.

**Two rules we tested and rejected.** We looked at human labels for 121 other queries (not practice, exam or check):
- "If the text does not mention a detail, let it pass." Wrong: with one query word missing from the text, humans say Partial for 73% of products and Exact for 19%.
- "If the query is only a name, other products are Irrelevant." No support: the few such queries there were labeled Partial.

**What v5 changes** (only general things, following Anthropic's prompt guide for Claude): the purpose of the ratings is explained; pairs come first and instructions last; each part sits in its own tag; the query is read before the product; the note on missing names now covers any missing detail; four varied made-up examples. Its score on the 180 fresh check pairs decides whether it replaces v4.

### v4 against v5 on the 180 fresh check pairs (Haiku)

| Prompt | Kappa | Same answer | Judge minus human | Irrelevant found (of 60) |
|---|---|---|---|---|
| v4 | **0.759** [0.62, 0.85] | 148 / 180 | +0.067 | 46 |
| v5 | 0.661 | 134 / 180 | +0.178 | 30 |

- **v4 stays and is now frozen**, by the rule fixed in advance. v5 is dropped.
- **Why v5 lost.** It called 16 products Partial or Exact that v4 correctly called Irrelevant. Reading the query first did not stop the bending: for "alter furniture" it wrote "furniture protection" because the products were furniture covers. The wider note ("what is not shown") may also invite Partial: a wrong kind of product was noted as a missing detail.
- **The size of the gap is uncertain.** v4 minus v5 is +0.098, interval [-0.01, +0.23], and 10 of those 16 products belong to one query ("alter furniture").
- **v4 is not just fitted to the practice pairs.** On searches it was never tuned on it scores 0.759, against 0.737 in practice. The Irrelevant check pairs come from the top 50 and may be easier than the exam's top 10 ones.

### The exam: 200 pairs, taken once (Haiku, prompt v4)

**Linear weighted kappa 0.763: passed** (at least 0.6 needed). Same answer 163 / 200, no unreadable answers. Two of the 1,861 pairs were missing from the first replies and were asked again, as planned.

| Human \ judge | Exact | Partial | Irrelevant |
|---|---|---|---|
| Exact | 63 | 3 | 0 |
| Partial | 8 | 57 | 2 |
| Irrelevant | 4 | 20 | 43 |

**The judge leans kind:** judge minus human is +0.155, mostly from 20 Irrelevant products it called Partial. The 1,000 redraws are there to test whether this lean could create the ranker's gain.

## Filled labels: is the ranker's gain real? UNPROVEN

`scripts/fill_blanks.py`. The judge's labels fill the 1,661 blanks in the top 10s. Human labels are never replaced, and nothing is trained on judge labels.

| Blanks count as | BM25 | dense | RRF | ranker v1 | v1 minus RRF | 95% interval |
|---|---|---|---|---|---|---|
| 0 (original) | 0.730 | 0.739 | 0.768 | 0.789 | +0.0215 | [+0.0107, +0.0327] |
| **the judge's label** | 0.784 | 0.840 | 0.839 | 0.842 | **+0.0037** | **[-0.0049, +0.0130]** |

**The rule had two parts, and both were needed:**
1. Main interval above zero: **no** (it includes zero).
2. At least 950 of 1,000 redraws above zero: **yes** (1,000 of 1,000; mean +0.0080, range [+0.0038, +0.0124]).

So the gain is reported as **unproven**. Most of the original +0.0215 came from counting blanks as misses: RRF shows 554 blanks and the ranker 414, and the judge calls 77% of RRF's and 79% of the ranker's Exact or Partial.

**Why the two parts disagree.** They ask different questions. The redraws ask "could the judge's mistakes have created this gain on these 480 queries?" (no). The main interval asks "would the gain hold on other queries?" (cannot say): the ranker is better on 29% of queries, worse on 28% and equal on 43%. The redraws keep the queries fixed, so their narrow range is not evidence that the gain holds in general.

**The judge is kind on the blanks.** It answered Exact 24%, Partial 44%, Irrelevant 32%. Corrected for its exam mistakes, the estimate is Exact 18%, Partial 34%, Irrelevant 48%. The filled scores in the table are therefore probably somewhat too high for every system.

### Exploratory: dense search alone catches up

Not planned in advance, so it decides nothing. With blanks as 0, RRF beat dense by +0.0292 [+0.0150, +0.0433]. With filled labels the difference is -0.0012 [-0.0127, +0.0097], and ranker v1 minus dense is +0.0025 [-0.0073, +0.0122]. Dense has the most blanks (804), so counting them as 0 hurt it most. RRF still beats BM25 (+0.0549 [+0.0431, +0.0675]). These rows use the judge's labels as given, with no correction for its kindness, which could favour the system with the most blanks: dense.

**Exploratory: the same comparison corrected for the judge's kindness.** The same 1,000 redraws, for dense minus RRF: mean **-0.0070**, range [-0.0138, -0.0014], only **9 of 1,000** above zero. So once the judge's kindness is taken out, dense falls slightly *behind* RRF. The "dense catches up" result above came partly from a kind judge rating dense's 804 blanks too well. The redraws keep the 480 queries fixed, so this does not prove RRF is better on other searches; it does mean the clue in favour of dense is weak.

## Reranker: ADOPTED

A cross-encoder (`ms-marco-MiniLM-L6-v2`) reads the search and the product together and reorders RRF's top 50. Rules fixed beforehand: `docs/decisions.md`, "Reranker" rows. Scored once with `scripts/score_rerank.py`, after the frozen judge had labeled all 354 new blanks. 479 searches can be scored (one has no Exact or Partial product at all).

### All six systems

| System | NDCG@10, blanks as 0 (original) | NDCG@10, filled | Blanks in its top 10s |
|---|---|---|---|
| BM25 | 0.730 | 0.782 | 613 |
| dense | 0.739 | 0.838 | 804 |
| RRF | 0.768 | 0.837 | 554 |
| ranker v1 | 0.789 | 0.840 | 414 |
| reranker, untrained | 0.773 | 0.859 | 605 |
| **reranker, fine-tuned** | 0.780 | **0.863** | 598 |

The filled numbers for the first four moved a little from the ranker check (RRF 0.839 then, 0.837 now): the new labels found more good products, so the "perfect list" each system is compared with got better.

| Comparison | Original: gain, 95% interval | Filled: gain, 95% interval | Redraws: mean, range, above zero of 1,000 |
|---|---|---|---|
| **fine-tuned minus RRF** | +0.0119 [+0.0018, +0.0219] | **+0.0265 [+0.0175, +0.0357]** | +0.0221 [+0.0180, +0.0262], **1,000** |
| **fine-tuned minus dense** | +0.0411 [+0.0274, +0.0549] | **+0.0251 [+0.0148, +0.0353]** | +0.0284 [+0.0231, +0.0340], **1,000** |
| fine-tuned minus ranker v1 | -0.0096 [-0.0210, +0.0016] | +0.0228 [+0.0132, +0.0323] | +0.0144 [+0.0086, +0.0195], 1,000 |
| untrained minus RRF | +0.0053 [-0.0071, +0.0178] | +0.0223 [+0.0121, +0.0329] | not run |
| untrained minus dense | +0.0345 [+0.0207, +0.0482] | +0.0210 [+0.0098, +0.0321] | not run |
| fine-tuned minus untrained | +0.0066 [-0.0022, +0.0155] | +0.0042 [-0.0033, +0.0116] | not run |

Only the first two rows decide. **All four conditions hold, so the fine-tuned reranker is adopted.**

### What this does and does not show
- **Reading both texts together is what helps.** RRF moves from 0.837 to 0.863 filled.
- **Training on our labels added little that we can show.** Fine-tuned is only +0.0042 above the untrained model, and the interval includes zero.
- **Against ranker v1 the answer depends on the blanks.** With blanks as 0 v1 looks ahead; filled, the reranker is ahead. v1 was trained with blanks as 0, which favours it on that scale.
- **The judge is still a judge.** It called the new blanks Exact 26%, Partial 53%, Irrelevant 21% (earlier blanks: 24 / 44 / 32). Corrected for its exam mistakes, all 2,015 blanks are about Exact 18%, Partial 37%, Irrelevant 45%. The redraws allow for this. They assume it makes the same mistakes on the new messages, which held no exam pairs.
- **The choice differed between folds** (table below), so no one setting is clearly best.

### Validation: what the reranker gained over RRF per fold
These are **optimistic**: in each fold the best of 16 options was picked on these very searches.

| Fold | RRF | reranker | gain | chosen |
|---|---|---|---|---|
| 0 | 0.8773 | 0.8888 | +0.0114 | listwise, 4 passes, merged |
| 1 | 0.8278 | 0.8556 | +0.0278 | pointwise, 2 passes, alone |
| 2 | 0.8226 | 0.8502 | +0.0275 | listwise, 4 passes, alone |
| 3 | 0.8444 | 0.8673 | +0.0229 | pointwise, 3 passes, merged |
| 4 | 0.8571 | 0.8885 | +0.0314 | pointwise, 2 passes, alone |

They leave unlabeled products out, so they are not comparable with the test numbers above.

### Speed
Reranking 50 products for one search takes a **median 1.63 s** on the laptop CPU (i5-1135G7, 4 threads, 30 searches, fastest 1.45 s, slowest 2.34 s), not counting loading the model. Measured with the untrained model, which is the same size. That is slow for a search box.

### "7qt slow cooker"
| Place | RRF (NDCG 0.675) | Fine-tuned (NDCG 0.930) |
|---|---|---|
| 1 | 3 qt, Partial | 7 qt, Exact |
| 2 | 7 qt, Exact | 7 qt, Exact |
| 3 | 6.5 qt, Partial | 7 qt, Exact |
| 4 | 7 qt, Exact | 7 qt, Exact |
| 5 | 6.5 qt, Partial | 7 qt, Exact |
| 6 | 6.5 qt, Partial | 7 qt, Exact |
| 7 | 7 qt, Exact | 7 qt, Exact |
| 8 | 8 qt, Partial | 8 qt, Partial |
| 9 | 1.5 qt, Partial | 3.7 qt, Partial |
| 10 | 4 qt, Partial | 8 qt, Partial |

All labels here are human. The seven 7 qt cookers now fill places 1 to 7.

### 5 biggest gains and losses (fine-tuned against RRF, filled)
The reasons are our reading of the two top 10s, not a proven cause.

| Search | RRF → fine-tuned | What happened |
|---|---|---|
| 3/4 size mattress | 0.249 → 1.000 | RRF showed 3 and 4 inch toppers and pads; the reranker shows mattresses. |
| hardwood beds | 0.374 → 0.882 | RRF mixed in hardwood flooring; the reranker keeps solid wood beds. |
| pedistole sink | 0.398 → 0.863 | RRF put a dish rack and a faucet first; the reranker puts sinks first. Neither shows a pedestal sink. |
| beds that have leds | 0.136 → 0.600 | RRF put LED strip lights first; the reranker puts beds first, though most names show no LEDs. |
| one alium way | 0.148 → 0.520 | **Not a real improvement.** This is a brand neither system knows; both lists are mostly Irrelevant. The gain comes from two products the judge rated kindly (a window film, Partial; a wall shelf, Exact) moving to the top. |
| kraus ... faucet oletto | 0.772 → 0.472 | The reranker followed the brand "kraus" and pulled in Kraus colanders and strainers. |
| salon chair | 0.900 → 0.680 | Office chairs named "beauty salon chair" (Partial) rose above salon and massage chairs (Exact). |
| croscill ashton | 1.000 → 0.780 | A Croscill comforter set (Irrelevant) went first: brand followed, "ashton" dropped. |
| mom urn | 1.000 → 0.780 | Vases mentioning "mom" or "mothers day" went above urns. |
| mattress foam topper queen | 1.000 → 0.781 | Queen foam mattresses (Partial) rose above toppers: "topper" counted too little. |

The biggest gains came mostly from removing the wrong kind of product. The slow cooker search shows it can use a size, but one example does not prove that in general. A strong word, such as a brand, can still pull it off course.

## Serving: the fold 1 model, made fast

One fold model is shipped (fold 1: pointwise, 2 passes, reranker score alone). Rules fixed beforehand: `docs/decisions.md`, "Serving" rows. All five downloaded models load and match their saved scores (largest difference 0.008 on 5 validation searches each, limit 0.05).

### Speed: the third option was needed
| Step tried (ONNX, 8-bit) | Median to rerank one search |
|---|---|
| 1: 256 tokens, 50 products | 1.095 s |
| 2: 128 tokens, 50 products | 0.709 s |
| **3: 128 tokens, 30 products** | **0.418 s** (target 0.5 s) |

It was 1.63 s before. The 8-bit model file is a quarter of the size. 30 searches, laptop CPU.

### Quality check: passed, without much room
All five fold models on their own validation searches, fast version against the same model at full precision, 256 tokens and 50 products. 275 searches (274 can be scored).

NDCG@10: slow 0.8701, fast 0.8667, change **-0.0035, 95% interval [-0.0086, +0.0010]**. The limit was -0.01 for the lower end.

### Fold 1 on its 96 test searches
Scored once, after the speed settings were fixed. The judge labeled 16 new blanks first (`docs/serving-blanks.csv`). 95 searches can be scored.

| System | NDCG@10, blanks as 0 | NDCG@10, filled |
|---|---|---|
| RRF | 0.773 | 0.832 |
| fold 1, slow | 0.791 | 0.863 |
| **fold 1, fast (shipped)** | 0.793 | **0.868** |

| Comparison | Blanks as 0: gain, 95% interval | Filled: gain, 95% interval |
|---|---|---|
| slow minus RRF | +0.0177 [-0.0079, +0.0429] | +0.0309 [+0.0070, +0.0570] |
| **fast minus RRF** | +0.0201 [-0.0047, +0.0453] | **+0.0362 [+0.0138, +0.0612]** |
| fast minus slow | +0.0024 [-0.0084, +0.0132] | +0.0053 [-0.0061, +0.0171] |

- **With filled labels the shipped version beats RRF. With blanks as 0 we cannot say**, because the interval includes zero.
- These filled intervals take the judge's labels as given. The redraws that correct for its kindness were not planned for fold 1 and were not run, and the 16 new labels came from a message with no exam pairs.
- Fast and slow cannot be told apart here. The validation check, with more searches, leans slightly the other way.
- The whole method scored 0.863 on all searches. That is a different set of searches, so it is not compared directly with the numbers above.

### `search(query)`
`scripts/search.py`, in `src/searchit/serve.py`. On all 96 test searches it returns the same top 10 as the version that was scored. The score shown is the model's output squeezed into 0 to 1; it is not a probability.

| Step (median of 30 searches) | Time |
|---|---|
| BM25 | 1 ms |
| search to numbers | 18 ms |
| dense search | 4 ms |
| RRF | 1 ms |
| reranker | 391 ms |
| **total** | **416 ms** |

Loading everything once took 9 s (longer the first time after a restart).

**Two examples, both never seen by the model.** They were picked from the biggest gains and losses above, so they are not typical.
- **salon chair:** office chairs named "beauty salon chair" fill places 1 to 5, above the salon and massage chairs that humans marked Exact. This is the weakness seen before. Places 1 and 10 show the same product name.
- **3/4 size mattress:** all ten are mattresses, not the thin toppers RRF showed.

## Honest results

`scripts/honest_results.py`. Rules in `docs/decisions.md`. These numbers only describe; the adoption decision is unchanged.

### Is the first result Exact?
Searches that have a human-labeled Exact product somewhere in the shop. "With" and "without" an Exact mean human-labeled, in the filled rows too. A first result no human labeled counts as not Exact.

| Searches | Labels | RRF | Reranker | Difference, 95% interval |
|---|---|---|---|---|
| all 480, full reranker (379 with an Exact) | human | 249 (65.7%) | 261 (68.9%) | +3.2 points [-0.5, +6.9] |
| | filled | 263 (69.4%) | 276 (72.8%) | +3.4 points [-0.8, +7.4] |
| fold 1's 96, shipped fast (80 with an Exact) | human | 51 (63.8%) | 57 (71.3%) | +7.5 points [-2.5, +17.5] |
| | filled | 53 (66.3%) | 59 (73.8%) | +7.5 points [-2.5, +17.5] |

**We cannot say that the reranker puts an Exact product first more often than RRF.** Every interval includes zero. Unlabeled first results, human labels: 25 (RRF) and 24 of 379; 8 and 2 of 80.

### NDCG@10 with and without an Exact product

| Searches | Group | Labels | RRF | Reranker | Difference, 95% interval |
|---|---|---|---|---|---|
| all 480, full | with (379) | human | 0.774 | 0.789 | +0.015 [+0.004, +0.026] |
| | | filled | 0.832 | 0.854 | +0.023 [+0.013, +0.032] |
| | without (100) | human | 0.744 | 0.744 | +0.000 [-0.023, +0.024] |
| | | filled | 0.855 | 0.895 | +0.040 [+0.017, +0.067] |
| fold 1, fast | with (80) | human | 0.772 | 0.790 | +0.018 [-0.005, +0.043] |
| | | filled | 0.836 | 0.859 | +0.023 [+0.005, +0.041] |
| | without (15) | human | 0.778 | 0.807 | +0.029 [-0.063, +0.127] |
| | | filled | 0.811 | 0.916 | +0.105 [+0.003, +0.223] |

- One of the 101 searches without an Exact has nothing relevant at all under human labels, so 100 are scored.
- **A high score does not mean an exact product was shown:** searches with no human-labeled Exact still score 0.74 to 0.81 (human labels).
- On the 100 searches without one, the full reranker gains **+0.000 with human labels** and +0.040 with filled labels. That gain appears only with the judge's labels.
- Filled labels come from the judge, which leans kind. The fold 1 groups are small.

### "No exact match found" message: left out
Fold 1's 76 validation searches, shipped fast search, whole top 10, human labels:

| Group | Searches |
|---|---|
| an Exact among the 10 | 55 |
| all 10 labeled, none Exact | **6** |
| unknown (no labeled Exact, something unlabeled) | 15 |

The rule needs at least 15 "none" searches to choose a cut-off. There are 6, so **no cut-off was chosen, the message is not in the search, and the test check was not run.** This does not show that the message cannot work, only that these labels cannot set it up.

### HF_TOKEN warning: fixed
The dense model now loads from `.cache/huggingface` without contacting the Hub, and goes online only if it is not there. `scripts/search.py` runs without the warning.
