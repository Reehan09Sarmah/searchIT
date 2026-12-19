# Reciprocal Rank Fusion: merging BM25 and dense (Stage 3)

## The idea in simple words
We now have two searches that are good at different things (see `docs/results.md`):
BM25 is strong on names and exact words, dense is strong on meaning. Per query, BM25 alone reaches 72.3% of the relevant
products in its top 500, dense alone 69.7%, and **together 81.6%**.

**Reciprocal Rank Fusion (RRF)** merges the two ranked lists into one. It ignores the scores and uses only the **position** of each product in each list.
A product near the top of a list earns a lot of points from that list, a product far down earns few, and a product missing from a list earns nothing from it. Add the points from both lists, then sort.

    points from one list  =  1 / (k + rank)          rank 1 = best, k = a constant (usually 60)

    score(product)  =  1 / (k + rank in BM25 list)  +  1 / (k + rank in dense list)

The "hybrid" list is every product sorted by this total.

## A hand example
Five products, k = 60. The two lists (best first); each list has a product the other does not:

    BM25 list:   1. A    2. B    3. C    4. D                (E is not in it)
    dense list:  1. C    2. A    3. E    4. B                (D is not in it)

    A:  BM25 rank 1, dense rank 2   1/61 + 1/62 = 0.016393 + 0.016129 = 0.032522
    B:  BM25 rank 2, dense rank 4   1/62 + 1/64 = 0.016129 + 0.015625 = 0.031754
    C:  BM25 rank 3, dense rank 1   1/63 + 1/61 = 0.015873 + 0.016393 = 0.032266
    D:  BM25 rank 4, not in dense   1/64                               = 0.015625
    E:  not in BM25, dense rank 3   1/63                               = 0.015873

    Hybrid list:   A (0.032522)  >  C (0.032266)  >  B (0.031754)  >  E (0.015873)  >  D (0.015625)

What happened:
- **A and C**: near the top of both lists, so they lead. Each has one rank 1 (1/61), and A's other rank is 2 where C's is 3, so A wins by a hair (1/62 vs 1/63).
- **B**: only rank 2 and rank 4, but it is in *both* lists, so it still beats everything that is in only one.
- **D and E**: each is found by one search only, so each gets half the points. Agreement between the two searches is rewarded.
- A product that neither list contains is simply absent from the hybrid. The hybrid can only return products that at least one input found.

## Why rank-based and not score-based
The obvious idea is to add the scores. Same five products, with made-up but typical raw scores:

    BM25 scores:    A 14.2   B 13.9   C 9.1   D 8.7
    cosine scores:  C 0.82   A 0.80   E 0.79  B 0.74

    sum:  A 15.00   B 14.64   C 9.92   D 8.70   E 0.79

BM25 scores are on a scale of 0 to 30 or more and move with query length; cosine scores sit between 0.7 and 0.85 for almost everything.
Added raw, BM25 simply wins and dense hardly counts (E, which dense likes, falls to the bottom). Fixing this means rescaling each list
(min-max or z-score), and the rescaling itself is fragile: one outlier product stretches the whole range, and it differs for every query.

Ranks avoid the problem: rank 1 means "the best this search found" in both lists, whatever the numbers were. No rescaling, nothing to calibrate, nothing to fit on labels.

**The price:** RRF throws away how *big* the gap was. If BM25 has a clear winner (14.2 against 9.0 for the next) and in another query ten products are nearly tied, RRF treats rank 1 vs rank 2 the same in both.
It also cannot learn that, say, dense is more trustworthy for vague queries. (A learned ranker in a later stage can.)

## The constant k: how much the top positions matter
`1 / (k + rank)` falls as the rank grows; **k controls how steeply**.

- **Small k** (say 1): rank 1 is worth 1/2, rank 2 is 1/3, rank 5 is 1/6. The very top dominates; one search ranking a product first can beat the other search's disagreement.
- **Large k** (say 60): rank 1 is 0.0164, rank 5 is 0.0154. The points are almost flat, so *being in both lists* matters more than being first in one.

A concrete case. Product X is rank 1 in one list only. Product Y is rank 5 in both lists.

    k = 1:   X = 1/2  = 0.500      Y = 2/6  = 0.333      X wins   (top of one list beats a middling agreement)
    k = 60:  X = 1/61 = 0.0164     Y = 2/65 = 0.0308     Y wins   (agreement beats a single first place)

The default of 60 comes from the paper that introduced RRF (Cormack et al., 2009) and works well on many collections without tuning. We start there and test other values.

## Weights
Plain RRF counts both lists equally. A **weight** per list lets one search count more:

    score = w_bm25 / (k + rank_bm25)  +  w_dense / (k + rank_dense)

Same example, k = 60, with the dense weight halved to 0.5 (BM25 weight 1):

    A 0.024458   C 0.024070   B 0.023942   D 0.015625   E 0.007937

The top three are unchanged, but D (BM25 only) now beats E (dense only); at weight 1 it was the other way round. Weights decide who wins the disagreements.

## Diagram
    query ──┬──> [ BM25 ]  ──> top 1000 ids, ranked ──┐
            │                                          ├──> RRF: 1/(k+rank) per list, add up ──> sort ──> hybrid list (top 1000 kept)
            └──> [ dense ] ──> top 1000 ids, ranked ──┘

## Why we use it here, and its weakness
**Why:** it is the simplest fusion that works without training, the two searches have incompatible score scales, and the overlap numbers show real
complementarity (about 9% of relevant products found only by dense, about 12% only by BM25). The hybrid list will be the **shortlist** that a later
re-ranker sees, so what matters is that it contains the relevant products and keeps the best ones near the top.

**Weaknesses:**
- Uses only positions, not how confident each search was.
- Cannot judge a product on its own merits: it only mixes two opinions. If both searches miss a product, the hybrid misses it too.
- Two products tied in score: the order is arbitrary. We break ties by product id so results are repeatable.
- A product found by only one search is held back (half the points) even if that search is exactly right, such as a model name only BM25 can match. Weights and k partly correct this.
- The input lists have a depth; a product ranked below that depth in one list counts as absent there (see the knobs).

## The input lists must be long enough
We want to check shortlist sizes up to **k = 1000** (like notebook 04 for BM25). The hybrid can only return products that are in an input list,
so each input must be at least 1000 deep. We build **both inputs at 1000** (the existing searches take the depth as a setting; the earlier default of 500 is only a default).
The union of two 1000-lists holds between 1000 and 2000 distinct products; we sort it by RRF and keep the top 1000.
BM25 drops products with a zero score, so for a few queries its list can be shorter than 1000; that is fine.

## Knobs we will tune and what each one changes
| Knob | What it changes | Start | Values to try |
|---|---|---|---|
| **k** | How steeply the points fall with rank (see above). | 60 | 10, 30, 60, 100 |
| **dense weight** (BM25 weight fixed at 1) | Who wins the disagreements. Below 1: BM25 favoured. Above 1: dense favoured. | 1 | 0.5, 0.75, 1, 1.5, 2 |
| **input depth** | How far down each list a product can earn points. | 1000 | fixed, not tuned (set by the shortlist check) |
| **dense model** | `bge-small` or `bge-base` as the dense input. | both | see the decision rule below |

20 combinations of k and weight, cheap: the input lists are computed once and only the fusion is repeated.
**Choosing without cheating:** as before, k and weight are picked per fold using that fold's training queries only (by **capped Recall@500**), then scored on the held-out test queries.

## How we will measure it
Same setup as BM25 and dense, so numbers are comparable:
- **5 folds, split by query**, same folds (seed 0). Relevant = Exact or Partial.
- **Hybrid quality:** capped Recall@500 (the **primary** metric, used for every decision), plus Recall@500 and NDCG@10 as secondary, mean ± std over the folds, as a new row next to BM25 and dense.
- **Paired against both inputs.** Hybrid minus BM25, and hybrid minus dense, per query: mean difference, % of queries improved / worse / same, and a paired bootstrap 95% interval (10,000 resamples).
  This is the real test. A hybrid worse than its better input would mean the fusion is wasting information.
- **Both dense models.** Run the hybrid with `bge-small` and with `bge-base`, and compare the two hybrids with the same paired method.
  **Decision rule (fixed before seeing the results, recorded in `docs/decisions.md`):** we keep `bge-base` as the dense half only if the paired 95% interval of the **capped Recall@500** difference against the `bge-small` hybrid is **above zero** and the **mean gain is at least 0.01**; otherwise `bge-small` stays, as the cheaper model (half the storage, about 2.4 times faster to encode a query).
- **Shortlist size check, repeated for the hybrid list** (we said we would do it before fixing the shortlist size):
  - Recall@k and Exact-only Recall@k for k = 50, 100, 200, 300, 500, 1000, plotted and tabled as for BM25.
  - **Oracle NDCG@10**: sort the hybrid's top k by the true labels (best first) and compute NDCG@10, for k = 10, 20, 50, 100, 200, 300, 500, 1000. This is the ceiling for a perfect re-ranker, with one line on where it flattens.
  - Caveat to repeat: deeper ranks hold more unjudged products (counted as 0), so the ceiling at depth is probably underestimated.
- **Housekeeping:** results go to `docs/results.md`, choices to `docs/decisions.md`, and the winning settings to `configs/hybrid.yaml`.

## Decided by you (before building)
- The primary metric for the hybrid is **capped Recall@500**, because it is a shortlist for the ranker. k and the dense weight are tuned on it, per fold, on training queries.
- The `bge-base` rule uses it too, with the extra floor of a mean gain of at least 0.01.
- NDCG@10 and oracle NDCG@10 are secondary: reported, never used to decide.
