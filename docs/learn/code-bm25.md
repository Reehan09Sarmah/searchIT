# Code walkthrough: `bm25.py` and `eval/run.py`

How the code works, function by function: what goes in, what comes out, the steps in plain words,
and a tiny example. The ideas behind it are in `docs/learn/bm25.md` and `docs/learn/eval-metrics.md`.

```
products.csv --> product_text() --> tokens per product --> BM25Index (inverted index)
                                                                |
query text ----------------------------> search() --> ranked product ids
                                                                |
labels --> gains -----------------> evaluate() --> Recall / NDCG per fold
```

---

# `src/searchit/bm25.py`

## `tokenize(text)`
- **In:** a string (or a missing value).
- **Out:** a list of lowercase words.
- **Steps:** if the input is not text (a missing value), return an empty list. Otherwise lowercase it and pull out every run of letters and digits. Everything else (spaces, punctuation, broken characters) acts as a separator.
- **Example:**
  - `tokenize("All-Clad Pizza, 5 Drawer")` -> `["all", "clad", "pizza", "5", "drawer"]`
  - `tokenize(NaN)` -> `[]`
- **Why:** products and queries go through the same function, so "Chairs" and "chairs" always meet.

## `feature_values(features, names=SELECTED_FEATURES)`
- **In:** the raw `product_features` string (`"attr : value|attr:value|..."`) and the attribute names we want: `color, material, primarymaterial, style, finish, producttype`.
- **Out:** the tokens of the *values* of just those attributes.
- **Steps:** split the string at `|`; split each piece at the first `:` into name and value; if the name (trimmed, lowercase) is one of the wanted names, tokenize the value and add it. Pieces without a colon are skipped.
- **Example:** `"color : black|junk|style:modern|weight:3|primarymaterial : oak wood"` -> `["black", "modern", "oak", "wood"]`
- **Why:** the full features string is mostly weights and warranties (noise). We keep only what shoppers type.

## `product_text(row, with_features=False)`
- **In:** one product (a table row) and a switch for variant (a) or (b).
- **Out:** the product's token list, the "document" that BM25 indexes.
- **Steps:** tokenize the name and repeat it 3 times (so name matches count more); then add the tokens of the class, the category hierarchy and the description; if `with_features` is on, add the selected feature values. Missing fields become empty.
- **Example** (name "red sofa", class "Sofas", category "Furniture / Sofas", description "very soft", features "color : red"):
  - variant (a): `red sofa red sofa red sofa sofas furniture sofas very soft`
  - variant (b): the same, plus `red` at the end (red now appears 4 times)

## `BM25Index(ids, docs, k1=1.5, b=0.75)`
Builds the searchable index. Created once; used for every query.
- **In:** the product ids, one token list per product, and the two knobs.
- **Out:** an object holding everything `search` needs.
- **Steps in `__init__`:**
  1. Count each document's length, and the average length.
  2. For every document, count how often each word appears.
  3. File those counts under the word: word -> (which documents, how many times in each). That is the **inverted index**.
- **Example** (3 tiny products: `black leather sofa`, `sofa cover set for grey sofa`, `oak coffee table with glass top`):
  - lengths = `[3, 6, 6]`, average length = `5.0`
  - `black` -> documents `[0]`, counts `[1]`
  - `sofa` -> documents `[0, 1]`, counts `[1, 2]`

### `.scores(query_tokens)`
- **In:** the query as a list of tokens.
- **Out:** one BM25 score per product (an array as long as the catalog; 0 for products with no query word).
- **Steps:** start every product at 0. For each *distinct* query word that exists in the index: look up its documents; work out its IDF from how many documents contain it; for those documents add `IDF x tf x (k1+1) / (tf + k1 x length factor)`, where the length factor grows for longer-than-average documents. Words not in the index add nothing.
- **Example** (the index above, query `black sofa`): `[1.769, 0.631, 0.0]`, the hand example from `bm25.md`.
- **Note:** only the documents in a word's list are touched, so a query is cheap even with 43,000 products.

### `.search(query, k=500)`
- **In:** the query as text and how many results to keep.
- **Out:** a list of product ids, best first.
- **Steps:** tokenize the query; get the scores; sort best-first and keep the top `k`; drop anything with a score of 0 (it matched nothing).
- **Example:**
  - `search("black sofa")` -> `[101, 102]` (product 103 scores 0 and is dropped)
  - `search("black sofa", k=1)` -> `[101]`
  - `search("zzzz")` -> `[]`
- **Why drop zeros:** a product with no matching word is not a "result", and a shorter list is honest.

## `build_index(products, config=None)`
- **In:** the products table and, optionally, a config dict (`k1`, `b`, `variant`). If none is given it reads `configs/bm25.yaml`.
- **Out:** a ready-to-use `BM25Index`.
- **Steps:** choose variant (a) or (b) from the config (`b` adds the selected feature values); build every product's text with `product_text`; build the index with the config's `k1` and `b`.
- **Example:** config `{k1: 1.8, b: 0.45, variant: b}` -> an index whose `.k1` is 1.8 and `.b` is 0.45, and where the search `crimson` finds a product whose only mention of crimson is in its `color` feature.

# `src/searchit/config.py`

## `load_config(name, config_dir=CONFIG_DIR)`
- **In:** the config name, for example `"bm25"`.
- **Out:** a dict read from `configs/<name>.yaml`.
- **Example:** `load_config("bm25")` -> `{"k1": 1.8, "b": 0.45, "variant": "b"}`

---

# `src/searchit/eval/run.py`

## `_fold_scores(rank_fn, queries, gains_by_query, test_ids, k_recall, k_ndcg)`
Scores one fold's test queries.
- **In:** a search function (`query text -> ranked ids`), the query texts, the human gains per query, the ids of the test queries, and the two cut-offs (500 and 10).
- **Out:** for this fold, the average `recall`, `capped_recall` and `ndcg`.
- **Steps:** for each test query, run the search once, build its relevant set (Exact + Partial), compute the three metrics, then average each metric over the queries. A query where a metric is undefined (nothing relevant) is left out of that metric's average only.
- **Example:** two test queries with capped recall 0.5 and 1.0 -> the fold's capped recall is 0.75.

## `evaluate(rank_fn, queries, gains_by_query, folds, k_recall=500, k_ndcg=10)`
The one function the experiments call.
- **In:** the same, plus the list of folds from `query_folds`.
- **Out:** for each metric, `{"mean": ..., "std": ..., "folds": [one number per fold]}`.
- **Steps:** call `_fold_scores` once per fold (only the *test* queries are searched; BM25 has no training); then take the mean and the standard deviation of the fold scores.
- **Example** (the 3-product index, two queries, two folds with one test query each, cut-off 2). Query 1 ("black sofa") has relevant products {101, 103}, but search returns `[101, 102]`. Query 2 ("oak table") is found fully.
  - query 1: recall@2 = 1/2 = 0.5, capped recall = 1/min(2,2) = 0.5, NDCG@2 = 0.76
  - query 2: all three metrics = 1.0
  - capped recall per fold: `[0.5, 1.0]`, so `mean = 0.75`, `std = 0.25`
- **Why per fold, then average:** each query counts once, and the spread between folds tells us how much to trust a small difference (as with the two BM25 variants, where the gain was smaller than the spread).

---

## How the pieces are used together
`scripts/run_bm25.py`: load data -> `product_text` for every product -> `BM25Index` -> `evaluate(index.search, ...)`.
`index.search` is passed as the search function, so any later method (embeddings, RRF) only needs the same shape, `query text -> ranked ids`, to be scored the same way.
