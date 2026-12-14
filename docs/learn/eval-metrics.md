# Eval metrics: Recall@k, NDCG@k and the 5-fold split

## The idea in simple words
We need one fair "score" for any search method, so we can say "method B is better than method A".
The score comes from the human labels in `label.csv`: for a query, we know which products are
Exact, Partial or Irrelevant. We run a search method, look at the top `k` products it returns, and
check how well they match the labels.

- **Recall@k** asks: *of all the good products that exist for this query, how many did we get into the top k?*
  It cares about finding them, not about their order.
- **NDCG@k** asks: *did the best products land near the top?*
  It cares about order. A great product at rank 1 counts more than at rank 9.

## A tiny worked example (by hand)
Query: **"black dresser"**. Four products were judged by humans:

| product | label | gain used by NDCG |
|---|---|---|
| A | Exact | 2 |
| B | Partial | 1 |
| C | Irrelevant | 0 |
| D | Partial | 1 |

Our search returns this top 3 (k = 3): **C, A, B**. (D was not returned.)

### Recall@3
Relevant = Exact or Partial = {A, B, D}, so 3 products. In the top 3 we found A and B.

    Recall@3 = 2 / 3 = 0.667

(If only Exact counted, relevant = {A}, we found it: Recall@3 = 1 / 1 = 1.0.)

### NDCG@3
Each rank gets a discount, so lower ranks count less: `1 / log2(rank + 1)`.

    rank 1 -> 1 / log2(2) = 1.000
    rank 2 -> 1 / log2(3) = 0.631
    rank 3 -> 1 / log2(4) = 0.500

DCG = sum of (gain x discount) for what we returned, in order C, A, B:

    DCG   = 0*1.000 + 2*0.631 + 1*0.500 = 1.762

The best possible top 3 would be A, B, D (gains 2, 1, 1):

    IDCG  = 2*1.000 + 1*0.631 + 1*0.500 = 3.131

    NDCG@3 = DCG / IDCG = 1.762 / 3.131 = 0.563

### Why both numbers matter
If we had returned **A, B, C** instead of C, A, B:

    Recall@3 = 2/3 = 0.667   (same: still found A and B)
    DCG      = 2*1.000 + 1*0.631 + 0 = 2.631
    NDCG@3   = 2.631 / 3.131 = 0.840   (much better: Exact is first)

Recall did not change, NDCG did. They measure different things.

## Diagram
    query ----> search method ----> ranked list (top k)
                                        |
                          compare with label.csv answers
                                        |
              +-------------------------+-------------------------+
              |                                                   |
    Recall@k: how many good ones                   NDCG@k: were the best ones
    did we catch?  (order ignored)                 near the top?  (order matters)
              |                                                   |
              +----------- average over all test queries ---------+

## Why we use them here, and their weakness
- **Recall@k** suits the *first stage* (BM25, embeddings, RRF), whose job is to pull the good products
  into a shortlist so later stages can re-order them. If a good product is not in the shortlist, nothing later can fix it.
- **NDCG@k** suits the *final order* (ranker, reranker), where position matters, and it understands that
  Exact is better than Partial.

Weaknesses:
- **Most products are unjudged** (a typical query is labeled on about 0.5% of the catalog, see `docs/data.md`).
  We count an unjudged product as gain 0, so returning a great but unjudged product looks like a miss.
  Scores are therefore on the low side and best used to *compare methods*, not as absolute truth.
- **Recall@k is capped for small k.** A typical query has about 173 Exact+Partial products. Recall@10 can
  never exceed 10/173 = 6%. For recall we must use big k (like 100 or 500).
- **Queries with nothing to find.** 101 of 480 queries have no Exact product and 1 has no Exact or Partial.
  When a query has no relevant product, the score is undefined, so we skip it for that metric.
- Recall treats Partial the same as Exact; NDCG is sensitive to the gain numbers we pick.

## Knobs we will tune and what each one changes
| Knob | What it changes |
|---|---|
| `k` | How deep we look. Small k (10) judges the top of the page; large k (100-500) judges the shortlist. |
| What counts as relevant for Recall | Exact only = strict, few targets. Exact+Partial = lenient, many targets. |
| Gain per label (Exact 2, Partial 1, Irrelevant 0) | How much more an Exact is worth than a Partial in NDCG. Exact 3 / Partial 1 would punish Partial-first rankings more. |
| Linear gain vs `2^gain - 1` | The exponential form rewards top-quality items even more. |
| Unjudged products | We count them as 0 (a miss). Dropping them from the list is the lenient alternative. |

## Why 5-fold split BY QUERY
We have 480 queries. We want to learn from some queries and be graded on others
(see the "split by query" explanation: a model that has seen a query's other rows has an unfair head start).

**By query, not by pair:** first split the *queries* into groups, then every label row of a query goes
with its query. No query is ever on both the training side and the test side.

**5-fold:** shuffle the 480 queries once (fixed seed), cut them into 5 groups of 96.

    fold 1:  TEST = group 1 | TRAIN = groups 2,3,4,5
    fold 2:  TEST = group 2 | TRAIN = groups 1,3,4,5
    fold 3:  TEST = group 3 | TRAIN = groups 1,2,4,5
    fold 4:  TEST = group 4 | TRAIN = groups 1,2,3,5
    fold 5:  TEST = group 5 | TRAIN = groups 1,2,3,4

Every query is used as a test query exactly once. We report the **average over the 5 folds, and how much
it varies between folds**.

**Why not one split?** With only 480 queries, one test set of ~72 queries is noisy: if it happens to hold
the 20 easy "wall art" queries, the score looks great by luck. 5 folds use every query and show the spread.

**Methods that do not learn** (BM25, RRF) have nothing to train, but we still score them on the same 5
test groups, so every method is compared on the same queries.

Scores are averaged per query first (each query counts once), then across queries; otherwise queries with
thousands of labels would drown out the rest.

## Capped recall (`recall_capped_at_k`)
Plain Recall@k divides by *all* relevant products. If a query has 173 relevant products and k = 100,
even a perfect search can only return 100 of them: the best possible Recall@100 is 100 / 173 = **58%**.
That looks like a weak search but is just the ceiling.

**Capped recall** divides by what is possible instead:

    capped recall@k = hits / min(k, number of relevant)

A perfect search then scores 1.0 whatever k is. We keep both: plain recall says how much of everything
we found, capped recall says how close we got to the best possible.

Tiny example: relevant = {A, B, D}, we return A, B with k = 2.

    plain  recall@2 = 2 / 3         = 0.667
    capped recall@2 = 2 / min(2, 3) = 1.0   (we returned two good ones, the most possible in 2 slots)

When k is at least the number of relevant products, the two are equal.
