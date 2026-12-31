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

These only describe. The reranker stays adopted whatever they show.

## The message

The reranker gives every result a score from 0 to 1. If even the top score is low, we
print: **"No exact match found. Closest results:"**

A tiny example with the cut-off at 0.60:

| Search | Top score | Is the first result Exact? | Message shown? | Outcome |
|---|---|---|---|---|
| A | 0.95 | yes | no | correct silence |
| B | 0.90 | yes | no | correct silence |
| C | 0.55 | yes | yes | **wrong warning** |
| D | 0.40 | no | yes | correct warning |
| E | 0.45 | no | yes | correct warning |
| F | 0.85 | no | no | **miss** |

Here 2 of the 3 non-Exact searches are caught, 2 of the 3 warnings are right, and 1 of
the 3 Exact searches gets a wrong warning. A higher cut-off catches more and also
accuses more good results.

## How the cut-off is chosen

```
fold 1 validation searches            fold 1 test searches
(not learned from)                    (96, not used to choose)
        |                                      |
  run the shipped fast search            run it once
        |                                      |
  highest cut-off with at most  ------>  count right warnings,
  10% wrong warnings                     wrong warnings, misses
        |                                      |
  useful enough? no -> leave it out      still useful? no -> leave it out
```

## The HF_TOKEN warning

The model that turns text into numbers is already on the laptop, but the library still
asks the Hugging Face website about it, and the website answers with "you have no token".
We will load from the folder first and go online only if the model is not there. No token.

## Weaknesses

- **A score is not a chance of being right.** "salon chair" scores 0.99 with office chairs
  on top. The message cannot catch a confident mistake.
- **Few searches.** Fold 1 has about 96 validation searches, so 10% is only a handful and
  the cut-off may move on other searches.
- **Missing labels.** A first result that no human labeled cannot be called right or wrong
  when choosing the cut-off.
- The message is about the **first** result. An Exact product may still sit lower in the
  list. We count how often that happens.

## Knobs

| Knob | Set to | If you raise it |
|---|---|---|
| Wrong warnings allowed | 10% of Exact-first searches | higher cut-off, more caught, more good results accused |
| Cut-off | chosen by the rule above | warns more often |
| Bar for "useful" | catch 3 in 10, be right 6 in 10 | the message is dropped more easily |

The exact rules, fixed before any run, are in `docs/decisions.md`.
