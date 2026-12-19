# Decisions

| Decision | Choice | Why |
|---|---|---|
| Duplicate (query, product) pairs | Keep the highest label. 1,575 repeats, 14 with conflicting labels. | Keeping the highest label is the most generous choice, not the strictest: a pair counts as good if any judgement said so. Conflicts are rare (14 of 1,575 repeats), so the effect is negligible. |
| Unjudged products | Gain 0 (counted as a miss). | We cannot know their relevance; this is conservative and the same for every method, so comparisons stay fair. |
| Gains | Linear: Exact 2, Partial 1, Irrelevant 0. | Simple and easy to check by hand. |
| Queries with nothing relevant | Skipped per metric, not per query. A query with no Exact is still scored on a metric that counts Partial; it is dropped only from the metrics that are undefined for it. | Keeps as many queries as possible in each score. |
| Split | 5-fold by query, seed 0. | See `docs/learn/eval-metrics.md`. |
| BM25 `k1` / `b` | `k1 = 1.8`, `b = 0.45`, variant (b), stored in `configs/bm25.yaml`. | Chosen after viewing the all-query score grid, so a small amount of leakage is possible. The gain over the defaults is within noise (+0.004 NDCG@10, interval includes zero), so the leakage effect is negligible. |
| Config | Project BM25 settings live in `configs/bm25.yaml` and are read through `searchit.config.load_config` / `searchit.bm25.build_index`. The experiment scripts (`run_bm25.py`, `tune_bm25.py`) set their own variants and grids on purpose, because they compare settings. | One place to change the settings the rest of the project uses. |
| Downloads stay in the project | `uv` cache in `.cache/uv` (set in `pyproject.toml`), Hugging Face models in `.cache/huggingface` (passed as `cache_folder` in `searchit.dense.load_model`), torch is the CPU build (`pytorch-cpu` index in `pyproject.toml`). `.cache/` is gitignored. | The C: drive was almost full (about 5.6 GB free); everything now lives on E:. The `uv` cache path is relative, so run `uv` from the project root. |
| Dense max sequence length | Fixed at 256 tokens (not a knob). | A sample of 500 products had mean 105 tokens and p95 163; the full-catalog share within 256 is recorded in `docs/results.md`. A longer limit would mainly slow encoding. |
| Dense models | `bge-small-en-v1.5` (laptop CPU) and `bge-base-en-v1.5` (Colab GPU), same text recipe, no fine-tuning. | Laptop projections: small about 39 minutes, base about 3.2 hours, so base is encoded on Colab with `notebooks/colab_encode_products.ipynb`. |
| Description-length sweep (0/50/100/200) | Not run until the encoding time of one full encoding has been reported. | Each value re-encodes all products. |
| Dense query prefix | On (`configs/dense.yaml`: `query_prefix: true`). | Chosen on the training queries of every fold (5 of 5); it improves all three metrics for bge-small. |

