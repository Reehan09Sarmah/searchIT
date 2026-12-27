# Ranker v2: ignore stop words in the overlap features

This is a small follow-up to `docs/learn/ranker.md`. Nothing about LambdaMART changes. Only the three text-overlap features change, and one feature is added.

## What went wrong in v1 (the idea in simple words)
The three overlap features ask: *how many of the query's words appear in the product name (or text)?* v1 counted every word, including "for", "and", "with". A long product name has a lot of room for such words, a short name does not, so the feature ended up rewarding products for containing "for", which tells us nothing about the product.

Found in the loss analysis (`docs/results.md`): for "desk for kids" the ranker pushed five very long names containing "for" above ten Exact products.

## Tiny example by hand
Query "desk for kids". Two products:

| product name | words matched, v1 (3 query words) | v1 `name_overlap` | words matched, v2 (2 query words: desk, kids) | v2 `name_overlap` |
|---|---|---|---|---|
| "kids wrting desk wood" (Exact) | desk, kids | 2/3 = 0.67 | desk, kids | 2/2 = 1.00 |
| "kids desk and chair set ... **for** 3-15 years old student" (not judged) | desk, kids, **for** | 3/3 = 1.00 | desk, kids | 2/2 = 1.00 |

v1 told the trees "the long name is the better match". v2 gives both the same score, so the trees must decide with the other features (the hybrid position, the dense and BM25 signals).

```
  query:   "desk for kids"
                 |
   v1: [desk] [for] [kids]      3 words, "for" counts
   v2: [desk]       [kids]      stop words removed -> 2 words
                 |
   name_overlap = shared words / query words
```

## What changes
1. **`name_overlap`, `text_overlap`, `phrase_in_name`** drop 17 grammar words (a, an, and, the, of, for, to, in, on, with, at, by, from, is, are, that, or) from the query *and* from the product text before comparing. For the phrase feature they are removed from both sides first, so "bed with trundle" is looked for as "bed trundle". Words that carry meaning here ("full", "side", "top", "fire") are kept.
2. **New feature `query_length`**: the number of query words left after removing stop words. It is the same for all products of one query, so it can never reorder products by itself. It helps only in combination: `name_overlap = 1.0` means something different for a one-word query ("gold", where 36% of the shortlist has it) than for a four-word query, and the trees can now tell.
3. BM25 still uses its own tokenizer (stop words kept), so the shortlist and every other feature are exactly as in v1. Only 3 features change and 1 is added (14 in total). The table can be updated without re-encoding anything.

## Why we do this, and the weakness
- **Why:** it removes a bug we saw. It is a cheap change with a clear cause.
- **Weakness 1, a hand-picked list.** It is short on purpose, so it may miss a filler word. We first planned scikit-learn's 318-word list and dropped it before any run, because it also removes words like "full" (as in "full bed").
- **Weakness 2, not a clean test.** The v1 test queries were used to find the problem, so the same 480 queries and folds are used to judge v2. The adoption rule protects against noise, not against this. This is written down in `docs/decisions.md`.
- **Weakness 3, a narrow change.** Only 61 of the 480 queries contain one of the 17 words, so the average over all queries can move only a little.

## Knobs
There are none new. The stop-word list is fixed (not tuned), the grid, folds, variants and selection protocol are the same as v1 (`docs/decisions.md`). v2 is tested once.

## What we will measure (pre-registered in `docs/decisions.md`)
- **Decision:** NDCG@10 of v2 minus the current ranker (v1), paired per query: adopt v2 if the 95% interval is above zero. (A 0.01 floor on the mean gain was dropped before any run: it was there to justify extra cost, and this fix has almost none.)
- **Information only:** the same difference on the 61 queries that contain one of the 17 words.
- **Also reported:** v2 versus the RRF order, A versus B, importance and ablation, and the five v1 loss queries again.
