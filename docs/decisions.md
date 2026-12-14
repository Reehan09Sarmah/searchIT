# Decisions

| Decision | Choice | Why |
|---|---|---|
| Duplicate (query, product) pairs | Keep the highest label. 1,575 repeats, 14 with conflicting labels. | Rare, and the stricter judgement is simplest to explain. |
| Unjudged products | Gain 0 (counted as a miss). | We cannot know their relevance; this is conservative and the same for every method, so comparisons stay fair. |
| Gains | Linear: Exact 2, Partial 1, Irrelevant 0. | Simple and easy to check by hand. |
| Queries with nothing relevant | Skipped per metric, not per query. A query with no Exact is still scored on a metric that counts Partial; it is dropped only from the metrics that are undefined for it. | Keeps as many queries as possible in each score. |
| Split | 5-fold by query, seed 0. | See `docs/learn/eval-metrics.md`. |
