# Learning to rank: a model that orders the shortlist (Stage 5)

## The idea in simple words
So far every system ranks with a *fixed recipe*: BM25 counts words, dense measures meaning, RRF adds the two positions.
Nobody told them what *our* shoppers and annotators consider a good result.

**Learning to rank (LTR)** trains a model on our labeled queries. For each product on the shortlist we hand it a few numbers
(its **features**: BM25 score, dense score, rating count, how many query words it contains, ...) and the model learns
*which combinations of numbers go with Exact, Partial and Irrelevant*. At search time it scores every product on the shortlist and we sort by that score.

    BM25 score 14.2   dense 0.81   RRF rank 3    rating_count 420   name has 2 of 2 query words     ->  model says 1.7
    BM25 score  9.1   dense 0.62   RRF rank 220  rating_count  12   name has 1 of 2 query words     ->  model says -0.4

The model does not read the product text. It only sees the numbers. All the intelligence about *meaning* has to be in the features.

## Where it sits
    query ──┬──> BM25  ─┐
            │           ├──> RRF ──> shortlist of 500 ──> features per product ──> ranker ──> sorted ──> top 10
            └──> dense ─┘            (recall job)                                  (precision job)

The shortlist is built for **recall** (find the relevant products: the 500-product list, chosen in Stage 3).
The ranker has the **precision** job: put the best ones in the first 10 places. It only *reorders* the 500, so Recall@500 cannot change.
The most any ranker can score is the oracle ceiling we measured: **NDCG@10 = 0.979** at k = 500. The hybrid order (RRF) scores about 0.77 today. The room in between is what the ranker can win.

## Pointwise, pairwise, listwise: three ways to teach a ranking
Take one query with three products: A is Exact (2), C is Partial (1), B is Irrelevant (0). The right order is A, C, B.

**Pointwise: predict each product's label on its own.** The model is asked "what is the label of A?", then of B, then of C, and is punished by how far each guess is from the truth (squared error).
- Easy to understand and to train (ordinary regression).
- It cares about the *size* of each error, not about the *order*. A model that predicts 1.4, 1.6, 0.1 for A, C, B has errors of 0.6, 0.6, 0.1 and puts C ahead of A. Another model with the same errors might get the order right. The loss cannot tell.

**Pairwise: learn which of two products should come first.** Every pair with different labels is a small question: A vs B, A vs C, C vs B. The model is punished when the worse product scores higher than the better one.
- It cares about order, which is what we want.
- All pairs count the same. Putting a product at rank 400 above one at rank 401 is punished as hard as mixing up ranks 1 and 2, though a shopper never sees rank 400.

**Listwise: judge the whole list at once, in terms of the metric.** The loss looks at the full ordering and at the measure we actually care about (NDCG).
- Matches the goal. Hard to do exactly, because sorting is not smooth and cannot be trained with ordinary gradients.
- LambdaMART (next section) gets the benefit of listwise with a trick.

## LambdaMART, step by step
The name has two halves.

**MART = Multiple Additive Regression Trees**, in other words gradient-boosted decision trees.
Start with every product at score 0. Repeat: look at how wrong the order is, train a **small decision tree** to fix part of it, add that tree's output (times a small *learning rate*) to the scores. After a few hundred small trees, the scores order the products well. Each tree is a handful of "if feature < value" questions, like a flow chart.

**Lambda = the push each product needs.** For every product the model computes a number (a *lambda*): positive means "move this product up", negative means "move it down", and its size says how strongly. The next tree is trained to predict these pushes from the features.
The key trick: each pair's push is **weighted by how much NDCG would change if the two products swapped places**. Mistakes at the top of the list count a lot, mistakes at the bottom count almost nothing. That is how a pairwise method becomes listwise.

### A tiny example by hand
One query, three products, the project's linear gains (Exact 2, Partial 1, Irrelevant 0), position discount `1 / log2(position + 1)` as in `docs/learn/eval-metrics.md`.

    product   label   current model score
    A         2       0.1
    B         0       0.5
    C         1       0.3

Sorted by score the order is **B, C, A**: the worst product first, the best last.

    DCG   = 0 x 1.000 + 1 x 0.631 + 2 x 0.500 = 1.631
    ideal = 2 x 1.000 + 1 x 0.631 + 0 x 0.500 = 2.631 (order A, C, B)
    NDCG  = 1.631 / 2.631 = 0.620

All three pairs are in the wrong order. For each, how much would NDCG gain if the two swapped places?

    pair (better, worse)   order after the swap   NDCG after   gain |dNDCG|
    A over B               A, C, B                1.000        0.380
    C over B               C, B, A                0.760        0.140
    A over C               B, A, C                0.670        0.050

Each pair also has a "how wrong are we" factor, `1 / (1 + e^(score_better - score_worse))`, which is near 0.5 when the better product scores a little below the worse one and near 1 when it scores far below:
A over B: score gap 0.1 - 0.5 = -0.4, factor 0.599. C over B: gap -0.2, factor 0.550. A over C: gap -0.2, factor 0.550.

    pair push = |dNDCG| x factor:    A over B 0.228     C over B 0.077     A over C 0.027

Each product collects its pushes (+ when it is the better product of a pair, - when it is the worse one):

    A:  +0.228 (over B) + 0.027 (over C)  = +0.255     move up, strongly
    B:  -0.228 (under A) - 0.077 (under C) = -0.305    move down, strongly
    C:  +0.077 (over B) - 0.027 (under A)  = +0.050    barely moves

Look at what the weighting did: A over B (the pair that costs the most NDCG) dominates; the small A-over-C quarrel hardly matters.

Now the tree. Suppose the features are the dense score (A 0.80, C 0.76, B 0.55) and the tree finds the rule *"dense score at least 0.70?"*. It gives the same number to everything that lands in the same box: the average push in that box.

    dense >= 0.70  (A and C):  average push (+0.255 + 0.050) / 2 = +0.153
    dense <  0.70  (B):        push -0.305

With learning rate 0.5 the scores become `A 0.1 + 0.076 = 0.176`, `C 0.3 + 0.076 = 0.376`, `B 0.5 - 0.153 = 0.348`.
New order: **C, B, A**, NDCG 0.760, up from 0.620. A is still last; the next round recalculates the pushes (now A over B and A over C are the big ones) and the next tree works on them.
A real model does this about a hundred or more times, with real features, over 240,000 rows, and each tree has many more splits. The mechanics are the same.

### Why it is the standard choice
It handles numbers on different scales, missing values and interactions (for example "high rating count only matters when the dense score is also high") without any tuning of the features, trains in seconds on 240,000 rows on a laptop, and optimises something close to NDCG directly.

## Features: from what we already have
Every product on the shortlist becomes one row of numbers. Everything below can be computed at search time from the query and the product alone.

| Group | Features | Where it comes from |
|---|---|---|
| BM25 | BM25 score; BM25 score divided by the query's best BM25 score; rank in the BM25 list (1001 if outside) | `bm25.py` (the index can score any product for any query) |
| Dense | cosine score; cosine minus the query's best cosine; rank in the dense list (1001 if outside) | product vectors times the query vector |
| RRF | position in the hybrid list (1 to 500); the RRF score | `hybrid.py` with `configs/hybrid.yaml` |
| Popularity | `rating_count`; `average_rating` | `product.csv` (my addition: average_rating) |
| Text overlap | share of query words found in the product name; share found in the whole product text; query phrase appears in the name (0/1) | same tokenizer as BM25 |

13 numbers per product.

Why both a raw score and a "relative to the query's best" version: a BM25 score of 14 is excellent for one query and mediocre for another. Trees split on the number itself, so we give them a version that means the same thing in every query.
Why ranks as well as scores: the ranks are the same kind of information RRF uses, and they do not depend on scale.

**Missing ratings.** 9,452 of 42,994 products (22%) have no rating at all (missing, not zero). We leave them as "missing": the trees handle that, and "has no rating" can itself be a signal.
**Scale.** Trees only care about the order of values, so `rating_count` (median 42, max 109,226) needs no log or rescaling.

**A weak spot to watch:** rating_count is not about the query; it favours popular products. If annotators did not reward popularity, the ranker should learn to ignore it, and we will check this (see the ablation below).

## What must not be a feature: `query_class`
`query.csv` has a column `query_class` (for example "salon chair" is "Massage Chairs", "dinosaur" is "Kids Wall Décor"; 188 different values). It looks like a free, useful feature. **It must not be one.**

1. **It is close to the answer key.** We checked: how often does a labeled product's `product_class` equal the query's `query_class`?

       Exact       64.1% of the 25,479 Exact pairs
       Partial     46.0% of the 145,675 Partial pairs
       Irrelevant   3.9% of the 60,719 Irrelevant pairs

   A single feature "the classes match" separates the labels almost perfectly. A model using it would score very well on our test queries and would be learning the labels, not how to search. How the class was assigned is not documented in the files we have, but the pattern suggests it was produced with knowledge of which products matched the query.
2. **A shopper does not hand us a class.** At search time all we have is the typed text. To use a class we would need to *predict* it from the text, and our predictor would be wrong sometimes, while the model had been trained on always-right classes. It would break in real use in a way our test never shows.
3. **Splitting by query does not protect us.** The leak is inside each query's own rows, so the test queries carry it too. The numbers would look good and mean nothing.

The same rule covers anything built from the labels or the query id: the feature list is a fixed, written list, and a test checks that no column outside it reaches the model. (If we want a class feature later, it must be predicted from the query text by a model trained on training queries only.)

## Training on the 500-shortlist with graded labels
**Rows.** For every query take the hybrid's top 500 (as configured in `configs/hybrid.yaml`, bge-small): 480 queries x 500 = **240,000 rows**, each with its features and a label.
**Why only the shortlist:** it is exactly what the ranker will see in use. Training on random products would be too easy (any rug is clearly wrong for "sofa") and would teach nothing about the hard cases at the top.
**Graded labels.** Exact = 2, Partial = 1, Irrelevant = 0, the same gains as our metric (`docs/decisions.md`). The ranker is told that an Exact product is worth twice a Partial one, not just "relevant or not".
**Groups.** The learning library needs to know which rows belong to the same query (500 each): products are compared only inside their own query.
**Unjudged products.** In the hybrid's top 500, **56.7% are not judged** (Exact 8.4%, Partial 28.7%, Irrelevant 6.3%). As in our evaluation they get label 0. This is noisy: some of them are probably good products nobody labeled, and the ranker may learn "looks like a product somebody labeled" rather than "is relevant".
We will therefore try two versions and keep the one that scores better on the training queries:

- **(A) unjudged = 0**, consistent with how we score.
- **(B) train only on judged rows**, so the model learns from clean labels; we still score it on all 500 with unjudged = 0.

How many relevant products the shortlist holds per query: median 143, but 11 queries have fewer than 10 and 5 have none. 104 queries have no Exact product in the shortlist. For those the ranker has nothing to promote to the top.

## 5-fold by query, without peeking
Same folds as every other stage (`query_folds`, seed 0): 96 test queries per fold, about 384 training queries.
For one outer fold:

    the 4 other folds ──> training queries ──┬──> 80%: fit the trees
                                              └──> 20% (by query): validation, decides when to stop adding trees and which settings win
    the held-out fold ──────────────────────────> test queries: scored once, never used to choose anything

Everything that gets *chosen* (number of trees, settings, version A or B) is chosen on training queries only. The reported number is the mean and standard deviation of NDCG@10 over the 5 test folds, as before.
Because the same query never appears in both training and test, the model cannot memorise a query's products.

## Knobs we will tune and what each one changes
| Knob | What it changes | Values to try |
|---|---|---|
| number of trees (boosting rounds) | More trees fit the training queries more closely; too many memorise them. | chosen by early stopping on the validation queries, at most 500 |
| learning rate | How much each tree is trusted. Small = slow and careful. | 0.03, 0.1 |
| leaves per tree | How complex one tree is (how many interactions it can capture). | 7, 15, 31 |
| minimum rows per leaf | Stops a leaf from resting on a handful of rows. | 20, 100 |
| label gains | How much more an Exact is worth than a Partial. | 0, 1, 2 (like the metric); 0, 1, 3 (the library default) |
| NDCG cut-off in training | Whether pairs deep in the list matter. | top 10 or top 30 |
| unjudged handling | Version A or B above. | A, B |

12 combinations of (learning rate, leaves, minimum rows), chosen per fold on validation NDCG@10; label gains, the NDCG cut-off and version A or B are then tried one at a time around the best combination. The library is **LightGBM** (`LGBMRanker`, objective `lambdarank`), an ordinary Python package that runs on a laptop CPU; it will be added to `pyproject.toml` at build time, with downloads staying inside the project.

## How we will measure it
- **Primary metric: NDCG@10** (the ranker's job is the top of the list). Recall@500 is unchanged by construction and printed only as a sanity check.
- **Compared with:** the RRF order of the same 500 (the hybrid, mean NDCG@10 about 0.77), the dense order and BM25 alone (0.731), and the oracle ceiling (0.979).
- **Paired comparison** against the RRF order, per query: mean difference, percent improved / worse / same, 95% bootstrap interval of the mean difference (10,000 resamples).
- **Ablation:** drop one feature group at a time (popularity, text overlap, BM25, dense, RRF) and rerun. This tells us which features carry the gain and whether `rating_count` is helping or only along for the ride. Feature importances are printed too, with the caution that importance is not the same as helpfulness.
- **Examples:** the same five queries as notebooks 02, 03 and 05, hybrid vs ranker side by side, and "oriental vanity" in particular (the hybrid scores 0.000 there; the ranker's chance of fixing it is the shortlist check we did: 230 relevant products in the top 500).
- **Leakage guard:** a test that the model's input columns equal the written feature list and contain nothing built from labels, gains, `query_id` or `query_class`.

## Proposed before building (to be recorded in `docs/decisions.md` *before* the first run, as we did for the hybrid)
1. **Adopt the ranker only if** the paired 95% interval of the NDCG@10 gain over the RRF order is above zero **and** the mean gain is at least 0.01. Otherwise the hybrid order stays.
2. **Primary metric NDCG@10; everything else is secondary.** Settings and version A or B are chosen by NDCG@10 on training queries only.
3. **Fixed shortlist:** the 500 products of the hybrid in `configs/hybrid.yaml` (bge-small), not re-tuned per fold. (The hybrid's own k and weight were chosen on all queries, a mild and recorded leak; the per-fold choices were identical.)

## Why we use it here, and its weaknesses
**Why:** the earlier systems cannot be taught what *our* annotators call relevant; LambdaMART can, with a small and fast model, and it uses signals none of the three had together (popularity, text overlap, both scores at once).

**Weaknesses:**
- It cannot add anything the shortlist lacks, and cannot help the 104 queries with no Exact product on it.
- It sees numbers, not text: if a feature does not capture something (a brand name, an exact size), the ranker cannot know it. A cross-encoder re-ranker (the next stage) reads the text.
- Only about 384 training queries per fold: the model can overfit and the fold-to-fold spread is large (about ± 0.03 on NDCG@10 so far). A real gain needs to beat that noise, which is why the adoption rule uses the paired interval.
- The labels are noisy: 56.7% of the shortlist is unjudged and counted as 0.
- Popularity features can reward products that were simply shown more often.
