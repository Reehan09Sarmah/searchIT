# Decisions

| Decision | Choice | Why |
|---|---|---|
| Duplicate (query, product) pairs | Keep the highest label. 1,575 repeats, 14 with conflicting labels. | Keeping the highest label is the most generous choice, not the strictest: a pair counts as good if any judgement said so. Conflicts are rare (14 of 1,575 repeats), so the effect is negligible. |
| Unjudged products | Gain 0 (counted as a miss). | We cannot know their relevance; this is conservative and the same for every method, so comparisons stay fair. |
| Gains | Linear: Exact 2, Partial 1, Irrelevant 0. | Simple and easy to check by hand. |
| Queries with nothing relevant | Skipped per metric, not per query. A query with no Exact is still scored on a metric that counts Partial; it is dropped only from the metrics that are undefined for it. | Keeps as many queries as possible in each score. |
| Split | 5-fold by query, seed 0. | See `docs/learn/eval-metrics.md`. |
| BM25 `k1` / `b` | `k1 = 1.8`, `b = 0.45`, variant (b), stored in `configs/bm25.yaml`. | Chosen after viewing the all-query score grid, so a small amount of leakage is possible. The gain over the defaults is within noise (+0.004 NDCG@10, interval includes zero), so the leakage effect is negligible. |
| Config | Project BM25 settings live in `configs/bm25.yaml` and are read through `searchit.config.load_config` / `searchit.bm25.build_index`. The experiment scripts (`run_bm25.py`, `tune_bm25.py`) set their own variants and grids on purpose, because they compare settings. | One place to change the settings the rest of the project uses. |
