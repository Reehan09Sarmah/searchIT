# Serving: making the reranker usable

## The idea in simple words
So far we ran experiments: score 480 searches, compare numbers. Now we want one thing you can call:

    search("7qt slow cooker")   ->   10 products, each with name, class and score

Three jobs stand in the way: make **one** model out of five, make it **fast**, and join the steps into **one path**.

## 1. Five models become one
In the tests we made five models. Each learned from some searches and was tested on the rest, which it had never seen. That is like five students who each study four chapters and are examined on the fifth: the marks are fair because nobody saw the questions.

For real use we want the best student, not five. So we train **one final model on all 480 searches**. More study material, so it should be at least as good.

But then **no unseen search is left to test it on**. So it has no test score of its own.

- **0.863 describes the method** ("fine-tune this model this way, and it reaches about this"). It is not the final model's mark.
- Also, in the test each fold chose its own settings. The final model uses one fixed setting.

### Which setting, and why
| Fold | Chosen in the test |
|---|---|
| 0 | listwise, 4 passes, merged with RRF |
| 1 | pointwise, 2 passes, alone |
| 2 | listwise, 4 passes, alone |
| 3 | pointwise, 3 passes, merged with RRF |
| 4 | pointwise, 2 passes, alone |

We take **pointwise, 2 passes, alone**. Pointwise won 3 of 5 folds, and so did "alone". On validation this setting was on average 0.003 below each fold's winner. Fold 0 is the exception: there it was 0.009 below, close to the worst of the 16.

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

We use the five test-time models on their own **validation** searches, because they never learned from those. If the fast way could be worse by more than 0.01, you hear about it before we use it.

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
        RERANKER: read search + product, 50 times ............. 1,630 ms
          |
          v
        top 10: name, class, score

About **1.7 s** in total, and the reranker is 97% of it. That is why only the reranker is being sped up. If it reaches 0.5 s, a whole search takes about 0.55 s.

Before the first search, the program must load everything once: the products, the BM25 index, the dense model and its index. On your laptop that took about a minute, mostly loading the language library and model. Later searches do not pay this again.

These are middle values over 30 searches.

### The score you will see
The model gives a raw number such as 2.3 or -4.1. We propose to squeeze it into 0 to 1, because training aimed at 1 for Exact, 0.5 for Partial and 0 for Irrelevant. The order stays the same. It is **not** a probability: 0.8 does not mean "80% sure".

## Why we do it, and the weaknesses
**Why:** a better order is useless if a shopper has left before it appears.

**Weaknesses:**
- **The final model is untested.** We trust the method, not a measured score.
- **The speed check borrows other models.** The test-time models have their own settings, so the check shows what shrinking does to this *kind* of model, not to the final one exactly.
- **The check skips unlabeled products,** as validation always did. It cannot see a change that only involves those.
- **Speed depends on the machine.** A busy or unplugged laptop will be slower.
- **The whole catalogue is held in memory,** which is fine for 42,994 products but not for millions.

## Knobs
| Knob | What it changes | Plan |
|---|---|---|
| Number format | 32-bit or 8-bit: speed against precision | 8-bit |
| Tokens read | Shorter is faster, sees less of the product | 256, then 128 if needed |
| Products reranked | Fewer is faster, lower ceiling | 50, then 30 if needed |
| Training setting | How the final model learns | fixed: pointwise, 2 passes, alone |
