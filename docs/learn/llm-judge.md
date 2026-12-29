# The LLM judge: labeling the products nobody labeled

## The problem in simple words
People labeled many (query, product) pairs as Exact, Partial or Irrelevant, but not all of them. An **unlabeled pair** is a query and a product that no person ever looked at. It is not marked wrong. It is simply blank. Our metric has to put a number there, and so far it puts **0**, the same as Irrelevant.

**A real example, "desk for kids".** This query has 1,385 labeled products. The ranker's first result is still not one of them:

> "kids desk and chair set, height adjustable school children study table with arc-shaped crossbar, lamp, bookstand, ... for 3-15 years old student" (class: Kids Desks)

It looks like a fine answer, but it counts as 0. The hybrid's first result, "kids wrting desk wood", is labeled Exact and counts as 2. So the ranker is punished here for showing a product nobody checked.

## Why this matters for our main result
Ranker v1 beat the hybrid (RRF) by +0.0215. We scored the same two lists three times, changing only what the blanks are worth:

| blanks worth | RRF NDCG@10 | ranker v1 NDCG@10 | v1 minus RRF | 95% interval |
|---|---|---|---|---|
| 0 (what we did so far) | 0.768 | 0.789 | **+0.0215** | [+0.0107, +0.0327] |
| 1 (Partial) | 0.848 | 0.851 | +0.0025 | [-0.0048, +0.0102] |
| 2 (Exact) | 0.825 | 0.812 | **-0.0134** | [-0.0216, -0.0054] |

The gain is there, gone, or reversed depending on a guess. The reason: in the top 10s, RRF shows 554 blank products and the ranker only 414. Treating blanks as 0 helps whoever shows fewer of them. The real answer is somewhere between, and only looking at the products can tell. (The first interval differs from the earlier [+0.0104, +0.0327] only through random resampling.)

"Blanks" here means the blanks in the pool below; the best possible ranking used by NDCG includes the filled values.

## What gets judged
All blank products in the top 10 of **BM25, dense, RRF or ranker v1**: **1,661 pairs from 251 queries** (checked; you expected 1,662). Taking all four systems means no system gets its blanks filled while another's stay empty. Human labels are never replaced.

## How the judge works
```
  data/judge/key.csv   (stays on this laptop: which id is which, human labels)
          |
          |  blind.jsonl: random id, query, product name, class, description
          v
  Colab T4: Qwen reads one pair + the guidelines  ->  {"label": "Partial"}
          |
          |  answers saved to Google Drive, one line at a time
          v
  laptop: join answers to the key  ->  trust check  ->  filled scores
```
- **Blind.** The file has no human labels, no system names and no ranks. The id is random, not the product id. The key file is never uploaded.
- **Mixed.** The 300 human-labeled pairs are shuffled among the 1,661 blank ones, so the judge cannot tell which is which.
- **One pair per request.** One product cannot influence the judgment of another. (The first plan grouped a whole query into one request to save API calls; on Colab there are no API limits.)
- **Instructions.** The WANDS annotation guidelines (what Exact, Partial and Irrelevant mean) go in the prompt, taken from the WANDS authors' published material, not from our memory. Answer in JSON.
- **Temperature 0:** the model always takes its most likely answer, so a rerun gives the same result on the same setup.
- **Resumable.** Every answer is written to Google Drive as soon as it exists. After a disconnect, ids already answered are skipped.

## The model
**Main judge: `Qwen/Qwen3-14B`, loaded in 4-bit** (bitsandbytes), thinking mode off. Version (Hugging Face commit): `40c069824f4251a91eefaf281ebe4c544efd3e18`.

Why this one:
- **Size.** 14.8 billion parameters at 4 bits is about 7.5 GB of weights; with working memory I estimate 9 to 10 GB, inside the T4's 16 GB (about 15 usable). This is an estimate until we load it.
- **Newer options.** Qwen has released newer generations since (up to Qwen4), but their sizes are 9B or 27B and up, not about 14B. `Qwen3.5-9B` is newer and would fit more easily; we chose size over age, as you asked for about 14B.
- **Cost.** Colab downloads about 30 GB of full weights each new session before shrinking them.

**Backup judge: Claude Code in a fresh session**, started in a separate folder (outside this project) that holds only the blind file and the guidelines. We record its model name too.

## The trust check
Before believing the judge, we test it on pairs where we already have the human answer.
- **300 human-labeled pairs** from the same top 10s: 100 Exact, 100 Partial, 100 Irrelevant.
- **100 of them (practice):** adjust the prompt, and choose between Qwen and the backup.
- **200 of them (exam):** the chosen judge, with a frozen prompt, is run on them **once**.

Colab gets a plain list of which ids to judge in practice. It holds no labels.

### Weighted kappa, with a tiny example
**Plain agreement** (share of equal answers) can look good by luck. **Kappa** asks: how much better than luck is the judge? 1 = perfect, 0 = no better than luck. **Weighted** means a near miss (Exact vs Partial) costs 1 and a far miss (Exact vs Irrelevant) costs 2.

Six pairs, as numbers (Exact 2, Partial 1, Irrelevant 0):

| pair | 1 | 2 | 3 | 4 | 5 | 6 |
|---|---|---|---|---|---|---|
| human | 2 | 2 | 1 | 1 | 0 | 0 |
| judge | 2 | 1 | 1 | 1 | 0 | 2 |
| cost (distance) | 0 | 1 | 0 | 0 | 0 | 2 |

- **Judge's average cost:** (1 + 2) / 6 = **0.50**.
- **Luck's average cost:** pair every human answer with every judge answer (36 combinations) and average the distance: 30 / 36 = **0.83**.
- **Weighted kappa** = 1 - 0.50 / 0.83 = **0.40**.

Four of six answers are equal (67%), yet kappa is only 0.40, mostly because of the one far miss. Our bar is 0.6.

## Why we do this, and the weaknesses
- **Why:** it turns "somewhere between +0.022 and -0.013" into a measured number.
- **The judge is a model, not a person.** Its mistakes can lean one way, for example kind to long, keyword-rich names, which the ranker also likes. Kappa does not show which way it leans, so we also look at the table of human answer against judge answer.
- **The exam is balanced, the real pool is not.** Equal thirds make all three labels testable, but kappa on the real mix could differ.
- **It sees only name, class and description.** Where the description is missing, the judge has little to go on.
- **It may have seen WANDS in its training** (the data is public). We cannot check this.
- **The practice set favours whatever we tune.** Only the exam number counts.
- **Judged only for these four systems.** A future system would bring new blank products.

## Knobs
| knob | what it changes |
|---|---|
| prompt wording and examples | how strict or kind the judge is; tuned on the 100 practice pairs only |
| Qwen or the backup | which judge takes the exam |
| description length in the prompt | how much the judge can read, against speed and memory |

Fixed: temperature 0, the model version, the 0.6 bar, the kind of kappa (linear weights).

## Rules fixed before any judging (`docs/decisions.md`)
1. Use the judge only if weighted kappa on the 200 exam pairs is **at least 0.6**.
2. The ranker's gain counts as confirmed only if the 95% interval of v1 minus RRF with the filled labels is **above zero**. Otherwise we report it as **unproven**.
3. Original and filled scores are always shown side by side.
4. Judge labels are for **evaluation only**, never for training.
