# Honest results

## The idea

Our main score, NDCG@10, is good for comparing methods but hard to feel. This stage adds
two plain numbers, and a message that admits when we probably found no exact match.

## Why NDCG alone can mislead

NDCG@10 compares our list with the **best list possible for that search**.

Search "3/4 size mattress". Suppose the shop has no exact product, only three "close"
ones (Partial). We show those three first. NDCG = **1.0**, a perfect score, yet the
shopper did not get what they asked for.

So we also report:

1. **First result is Exact:** out of the searches that have an Exact product somewhere in
   the shop, how often is it on top?
2. **NDCG@10 in two groups:** searches with an Exact product, and searches without.

These only describe. The reranker stays adopted whatever they show. The numbers for all
480 searches belong to the slower, full reranker, so we also show the shipped fast one on
fold 1's 96 test searches.

## The message

The reranker gives every result a score from 0 to 1. If even the top score is low, we
print: **"No exact match found. Closest results:"**

The message speaks about the **whole list**, so we check all 10 results. Each search
falls in one group:

- **Exact:** at least one of the 10 is a labeled Exact.
- **None:** all 10 are labeled and none is Exact.
- **Unknown:** no labeled Exact, but some of the 10 were never labeled. We cannot say.

A tiny example with the cut-off at 0.60:

| Search | Top score | Group | Message shown? | Outcome |
|---|---|---|---|---|
| A | 0.95 | Exact | no | correct silence |
| B | 0.90 | Exact | no | correct silence |
| C | 0.55 | Exact | yes | **wrong warning** |
| D | 0.40 | none | yes | right warning |
| E | 0.45 | none | yes | right warning |
| F | 0.85 | none | no | **miss** |
| G | 0.50 | unknown | yes | counted apart |

Here 2 of the 3 "none" searches are caught, 2 of the 3 judged warnings are right, and 1
of the 3 "Exact" searches gets a wrong warning.

## How the cut-off is chosen

```
fold 1 validation searches
        |
  run the shipped fast search
        |
  fewer than 15 "none" searches? ----- yes --> leave the message out
        |
  highest cut-off with wrong warnings on at most 10% of "Exact" searches
        |
  catches 30% of "none" and 60% of warnings right? -- no --> leave it out
        |
  run once on fold 1's 96 test searches
        |
  wrong warnings over 20% or under half right? ------ yes --> leave it out
```

## The HF_TOKEN warning

The model that turns text into numbers is already on the laptop, but the library still
asks the Hugging Face website about it, and the website answers with "you have no token".
We will load from the folder first and go online only if the model is not there. No token.

## Weaknesses

- **A score is not a chance of being right.** "salon chair" scores 0.99 with office chairs
  on top. The message cannot catch a confident mistake.
- **Few searches.** Fold 1 has fewer than 100 validation searches, so 10% is only a
  handful and the cut-off may move on other searches.
- **Missing labels.** Many top-10 lists hold a product no human labeled. Those searches
  are "unknown" and teach us nothing, so there may be too few "none" searches to choose
  a cut-off at all.

## Knobs

| Knob | Set to | If you raise it |
|---|---|---|
| Wrong warnings allowed | 10% of "Exact" searches | higher cut-off, more caught, more good results accused |
| Cut-off | chosen by the rule above | warns more often |
| Bar for "useful" | catch 3 in 10, be right 6 in 10 | the message is dropped more easily |

The exact rules, fixed before any run, are in `docs/decisions.md`.

## What we measured

- The reranker put an Exact product first in 261 of 379 searches, RRF in 249. The gap is
  too small to be sure it is real.
- Searches with no Exact product still score high on NDCG@10, so a high score does not
  mean an exact product was shown.
- **The message is left out.** Only 6 of 76 validation searches had all 10 results labeled
  with no Exact. We needed 15, so no cut-off was chosen.
