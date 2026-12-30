# Serving: making the reranker usable

## The idea in simple words
So far we ran experiments: score 480 searches, compare numbers. Now we want one thing you can call:

    search("7qt slow cooker")   ->   10 products, each with name, class and score

Three jobs stand in the way: pick **one** model out of five, make it **fast**, and join the steps into **one path**. There is no new training.

## 1. Which of the five models we ship
In the tests we made five models. Each learned from some searches and was examined on **96 searches it never saw**. It is like five students who each skip one chapter and are examined on it.

    fold 1's 480 searches
      |-- 305  learned from
      |--  76  used to choose its setting (never learned from)
      +--  96  never seen at all: its fair exam

We ship **one of these students**. Another idea was to train a new model on all 480 searches. It would have studied more, but then **no unseen search would be left to examine it**. We prefer a model we can test.

**Which one: fold 1** (pointwise, 2 passes, reranker score alone). "pointwise, 2 passes, alone" is the only full setting that two folds chose (1 and 4), and fold 1 is the first of them. That tie-break is arbitrary, and was fixed before looking at either fold's test score. We did **not** pick it by looking at test scores. Picking the student with the best exam mark and then quoting that mark would flatter us.

**What we will report**, on fold 1's own 96 searches:

| | What it tells us |
|---|---|
| Fold 1 model, slow and fast, against RRF, same 96 searches, with 95% intervals | the fair comparison for what we ship |
| 0.863, from all five models on all searches | the mark of the *method*, shown next to it |

The two are not measured on the same searches, so their difference means little. And 96 is few searches, so the interval will be wide. It may include zero even though the method as a whole passed.

### For the demo
A search fold 1 learned from will tend to look better than a new one. So each example is marked **never seen** (one of the 96) or **seen**. "7qt slow cooker" is one fold 1 **learned from**, so it is not proof of anything for this model. "3/4 size mattress" and "salon chair" are never-seen ones.

## 2. Making it fast
Today the reranker needs **1.63 s** for 50 products on your laptop. The target is **under 0.5 s**.

### ONNX: same model, faster engine
Our model runs inside PyTorch, a library built for *training* as well as running. **ONNX** is a standard file format for a finished model. A small engine (ONNX Runtime) reads that file and only runs it.

It is like a recipe. PyTorch is a test kitchen where you can still change everything. ONNX is the printed recipe card that a fast cook follows. Same dish.

### 8-bit: rounding the numbers
The model is about 23 million numbers. Each is stored in 32 bits, very precisely. **8-bit quantization** stores each as a whole number from -127 to 127, plus one shared step size.

With step size 0.01:

| True number | Stored whole number | Read back as | Error |
|---|---|---|---|
| 0.537 | 54 | 0.54 | 0.003 |
| -1.268 | -127 | -1.27 | 0.002 |
| 0.004 | 0 | 0.00 | 0.004 (the whole number is lost) |

Each number takes a quarter of the space, and the processor can handle more of them at once. The price is many tiny errors. Usually the order of products barely changes, but we will **check** and not assume. How much faster it gets we will **measure**, not promise.

### If that is not enough
| Step | What changes | What we give up |
|---|---|---|
| 1 | ONNX, 8-bit | a little precision |
| 2 | also read 128 tokens instead of 256 | the end of long product texts. 39% of our search-product pairs are longer than 128 tokens |
| 3 | also rerank only 30 products instead of 50 | products RRF put in places 31 to 50 can no longer reach the top 10 |

We stop at the **first** step that is under 0.5 s. A *token* is a word or a piece of a word.

### Checking that speed did not cost quality
Rerank the same searches twice with the same model: the slow full way and the fast way. Compare the NDCG@10, search by search.

We use all five test-time models on their own **validation** searches, because they never learned from those. If the lower end of the interval is below -0.01, we **stop** and you decide.

A tiny example, three searches:

| Search | Full | Fast | Change |
|---|---|---|---|
| A | 0.90 | 0.90 | 0.00 |
| B | 0.80 | 0.77 | -0.03 |
| C | 0.70 | 0.71 | +0.01 |

Average change -0.007. With many searches we also get a **95% interval**: the range the true average is likely in. The rule looks at its lower end.

## 3. The path of one search

    "7qt slow cooker"
          |
          +--> BM25: shared words, 42,994 products ............    3 ms
          |
          +--> turn the search into numbers ...................   34 ms
          |      --> dense: closest products ..................    5 ms
          |
          v
        RRF: mix the two lists, keep the top 50 ...............    1 ms
          |
          v
        look up the text of those 50 products
          |
          v
        RERANKER (fold 1 model): read search + product, 50x ... 1,630 ms
          |
          v
        top 10: name, class, score

About **1.7 s** in total, and the reranker is 97% of it. That is why only the reranker is being sped up. If it reaches 0.5 s, a whole search takes about 0.55 s.

Before the first search, the program must load everything once: the products, the BM25 index, the dense model, its index and the reranker. On your laptop that took about a minute, mostly loading the language library and model. Later searches do not pay this again.

These are middle values over 30 searches.

### The score you will see
The model gives a raw number such as 2.3 or -4.1. We propose to squeeze it into 0 to 1, because training aimed at 1 for Exact, 0.5 for Partial and 0 for Irrelevant. The order stays the same. It is **not** a probability: 0.8 does not mean "80% sure".

## Why we do it, and the weaknesses
**Why:** a better order is useless if a shopper has left before it appears.

**Weaknesses:**
- **One model learned from fewer searches** (305) than a model trained on all 480 would.
- **The fast version is what we ship,** so it gets its own score on the 96 searches too, once, after its speed settings are fixed. That score changes nothing.
- **The speed check uses five models,** and only one of them is shipped. It shows what shrinking does to this *kind* of model.
- **The check skips unlabeled products,** as validation always did. It cannot see a change that only involves those.
- **Speed depends on the machine.** A busy or unplugged laptop will be slower.
- **The whole catalogue is held in memory,** which is fine for 42,994 products but not for millions.

## Knobs
| Knob | What it changes | Plan |
|---|---|---|
| Number format | 32-bit or 8-bit: speed against precision | 8-bit |
| Tokens read | Shorter is faster, sees less of the product | 256, then 128 if needed |
| Products reranked | Fewer is faster, lower ceiling | 50, then 30 if needed |
| Which fold model | Which one is shipped | fixed: fold 1 |

## What we measured (after building)
- The first two speed steps were not enough. The third (8-bit, 128 tokens, 30 products) reranks in **0.42 s**.
- A whole search takes about **0.42 s**; the other steps were even faster than the times in the diagram above.
- Full numbers: `docs/results.md`, "Serving".

To try it: `uv run python scripts/search.py "red velvet sofa"`.

