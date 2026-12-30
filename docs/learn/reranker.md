# Reranker: a model that reads the search and the product together

## The idea in simple words
So far no system has read a search and a product **side by side**.

- **BM25** counts shared words.
- **Dense** turns the search into numbers and the product into numbers, *separately*, then compares the numbers.
- **RRF** mixes the two positions. **Ranker v1** looks at scores and counts, not at the text.

A **reranker** (also called a *cross-encoder*) puts both texts into one model at the same time:

    "7qt slow cooker"  +  "brentwood 3 qt . kitchen slow cooker ..."   ->   one score

Because it sees both, it can notice that **7** and **3** do not match. It is like the difference between comparing two people's CVs by a summary number, and reading both CVs next to each other.

It is slow, because it must read every (search, product) pair. So we do not run it on 42,994 products. RRF picks 50, and the reranker only puts those 50 in a better order.

## The real job: Exact above Partial
What humans said about the labeled products in RRF's top 50:

| Label | Share |
|---|---|
| Exact | 36% |
| Partial | 57% |
| Irrelevant | 7% |

(18% of the top 50 has no label and is left out of this table.)

So the main problem is **not** throwing out junk. RRF already finds the right *kind* of product. The problem is telling "exactly what was asked" from "nearly". When RRF's top 50 holds an Exact and a Partial product, it puts the Partial one first in **31%** of the cases.

**A real example from our data: "7qt slow cooker"** (RRF's order today)

| Place | Product | Human label |
|---|---|---|
| 1 | brentwood **3 qt** slow cooker | Partial |
| 2 | all-clad **7 qt** slow cooker | **Exact** |
| 3 | midea **6.5 qt** slow cooker | Partial |
| 4 | toastmaser **7 qt** slow cooker | **Exact** |
| 5 | all-clad electrics **6.5 qt** slow cooker | Partial |
| 6 | cuisinart **6.5 qt** slow cooker | Partial |
| 7 | zing **7 qt** digital slow cooker | **Exact** |

All seven are slow cookers. Only the size separates them, and the first place goes to the wrong size.

## Where it sits

    search --> BM25  --+
           |           +--> RRF --> top 50 --> RERANKER --> new order --> top 10
           +-> dense --+               reads "search + product text",
                                       50 times, one score each

**Why RRF's list and not ranker v1's?** v1's gain over RRF is unproven (`docs/results.md`, "Filled labels"). We build on the step we can defend.

**Why 50?** The *oracle* is the score of a perfect reranker that never makes a mistake. It can only use products that are on its list, so a longer list allows a higher score:

| List length | Best possible NDCG@10 (blanks as 0) | Products to read per search |
|---|---|---|
| 20 | 0.884 | 20 |
| **50** | **0.934** | **50** |
| 100 | 0.954 | 100 |

RRF scores 0.768 on the same scale. Going from 50 to 100 adds only 0.020 to the ceiling and doubles the reading time.

## A tiny example by hand
Four of the products above, with made-up reranker scores between 0 and 1:

| RRF place | Product | Label | Reranker score | New place |
|---|---|---|---|---|
| 1 | 3 qt | Partial (1) | 0.40 | 4 |
| 2 | 7 qt all-clad | Exact (2) | 0.95 | 1 |
| 3 | 6.5 qt | Partial (1) | 0.55 | 3 |
| 4 | 7 qt toastmaser | Exact (2) | 0.90 | 2 |

Each place is worth less than the one above it: 1.000, 0.631, 0.500, 0.431.

    before:  1 x 1.000 + 2 x 0.631 + 1 x 0.500 + 2 x 0.431 = 3.62
    after:   2 x 1.000 + 2 x 0.631 + 1 x 0.500 + 1 x 0.431 = 4.19   (the best possible)
    NDCG before = 3.62 / 4.19 = 0.86        NDCG after = 1.00

Same four products, better order. That is all a reranker can do.

## Two steps
**Step 1: the model as it comes (information only).** `cross-encoder/ms-marco-MiniLM-L6-v2`, about 23 million numbers inside, which is small. It learned from web searches: does this *passage* answer this *question*? It has never seen our labels. It may know that a sofa and a couch are close, but nobody told it that 6.5 qt is only "Partial" when 7 qt was asked for.

**Step 2: the same model, trained on our labels (this one decides).** Training on top of an already trained model is called **fine-tuning**. We show it a search, a product and the human label, and nudge its numbers so that Exact scores above Partial and Partial above Irrelevant. This runs on a free Colab GPU.

### How it learns: two ways to try
- **One product at a time (pointwise).** Aim for a score of 1 for Exact, 0.5 for Partial, 0 for Irrelevant. Simple, but it does not look at the order.
- **One list at a time (listwise).** Look at all labeled products of one search and push hardest where a swap would improve NDCG most. This is the same trick as in `docs/learn/ranker.md`, and it is closer to our real goal.

We try both and let the validation searches choose.

### The final order: alone, or mixed with RRF
The model learns from only about 307 searches, so it can make odd mistakes. RRF may steady it. Validation chooses, per fold:

- **(a) alone:** sort by the reranker's score.
- **(b) merged:** give each product points for its place in *both* lists, with our RRF formula (k = 100, equal weights), and sort by the total.

A tiny example:

| Product | RRF place | Reranker place | Merged points |
|---|---|---|---|
| A | 1 | 3 | 1/101 + 1/103 = 0.01961 |
| B | 2 | 1 | 1/102 + 1/101 = 0.01971 |
| C | 3 | 2 | 1/103 + 1/102 = 0.01951 |

Alone gives B, C, A. Merged gives **B, A, C**: RRF pulls A back above C. When two products tie (places 1 and 2 against places 2 and 1), the one RRF had higher stays higher.

The untrained model is shown on its own score only.

### What it may learn from
- **Human labels only.** Never the AI judge's labels. If we trained on the judge and then scored with the judge, the model could win by copying the judge's mistakes.
- **Unlabeled products are left out.** "Nobody looked" is not "Irrelevant". Calling them Irrelevant would teach the model to avoid unlabeled products, which is the same mistake that made ranker v1 look better than it was.

That leaves 19,631 labeled pairs in RRF's top 50, over 480 searches.

### Never testing on what it studied
Same 5 folds by search as every other stage:

    480 searches
      |-- 96 test searches: scored once, at the end of the fold
      +-- 384 training searches
            |-- 80%: the model learns from these
            +-- 20%: validation, used to choose the settings and when to stop

This is done 5 times, so every search is tested once, by a model that never saw it.

On the validation searches we also leave the unlabeled products out before computing NDCG@10. Otherwise we would pick the settings that avoid unlabeled products best.

## How we decide if it is better
A reranker will bring products into the top 10 that no human and no judge has looked at. Up to 3,086 products in RRF's top 50 are still in that state; only those that reach a top 10 matter. So the order of work is fixed:

    1. run both rerankers, write down their top 10s
    2. the frozen judge (Haiku 5.5, prompt v4) labels every new blank in those top 10s
    3. only then compute any score

**Adopt the fine-tuned reranker only if all four are true** (with filled labels):

| | against RRF | against dense alone |
|---|---|---|
| 95% interval of the NDCG@10 gain is above zero | needed | needed |
| at least 950 of 1,000 redraws are above zero | needed | needed |

- The **interval** asks: would the gain hold on other searches?
- The **redraws** ask: could the judge's kindness have created the gain? (The judge calls things a bit too good: +0.155 on the exam.)

Original scores (blanks as 0) are always shown next to the filled ones.

## Speed
A shopper waits for this step, so we will time it: the time to rerank 50 products for one search on your laptop (Intel i5-1135G7, no GPU). Fine-tuning does not change the model's size, so both versions should take about the same time.

## Knobs
| Knob | What it changes | Plan |
|---|---|---|
| List length | More products = higher ceiling, slower | 50, fixed |
| Way of learning | Pointwise or listwise | chosen on validation |
| Number of passes over the data | Too few: learns little. Too many: memorises | 1 to 4, chosen on validation |
| Learning rate | How big each nudge is | 0.00002, fixed |
| Final order | Trust the reranker alone, or let RRF steady it | chosen on validation |
| Text length | How much of the product it can read | 256 tokens, fixed; same product text as dense search |

## Why we use it, and its weaknesses
**Why:** it is the first step that can see that "7" was asked for and "3" was offered.

**Weaknesses:**
- **Slow.** Work grows with every product on the list.
- **It cannot add products.** 122 of 480 searches have no labeled Exact product in RRF's top 50. There it can only sort Partial above Irrelevant.
- **Few searches to learn from:** about 307 per fold. It may memorise.
- **It may still be weak with numbers.** Reading "7 qt" does not guarantee it understands that 6.5 is not 7.
- **Names it never saw** ("annex", "lowes") are hard for it, as they were for the judge.
- **Strict rule.** Four conditions must hold, so a small real gain may end up "unproven".
- **The judge's new labels come from new messages.** The judge's error rates were measured in messages that mixed exam pairs with blanks. We assume it behaves the same way on the new ones.
