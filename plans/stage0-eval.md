# Stage 0 Eval Harness Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax.

**Goal:** A data loader, Recall@k / capped recall / NDCG@k, and a 5-fold split by query, all tested against hand-computed values.

**Architecture:** Three small modules with plain functions: `data.py` (load + dedupe labels), `eval/metrics.py` (pure metric functions), `eval/split.py` (query folds). Metrics take a ranked list of product ids and a `{product_id: gain}` dict, so any search method can be scored.

**Tech Stack:** Python 3.11, pandas, numpy, pytest, ruff, uv.

**Spec:** `docs/learn/eval-metrics.md`, `docs/decisions.md`

## Global Constraints
- Code style (CLAUDE.md): short functions, clear names, very few comments; explanations live in docs.
- Gains: Exact 2, Partial 1, Irrelevant 0; unjudged product = gain 0; linear gain.
- Duplicate (query, product) pairs keep the highest label.
- A query is skipped for a metric only when that metric is undefined for it (returns `None`).
- Tests must not need `data/` (it is gitignored, CI has none): loader tests write tiny tab-separated files to `tmp_path`.
- No new dependencies (numpy comes with pandas).
- Commits carry no Claude co-author line.

## Review Focus
- Ranked list shorter than `k`: score what is there, no crash.
- Query with no relevant products: `recall_at_k`, `recall_capped_at_k`, `ndcg_at_k` return `None`.
- Unjudged product in the ranking counts as gain 0.
- Fewer queries than folds or `n` not dividing the count: folds still disjoint and cover every query.
- Conflicting duplicate labels: highest wins.

---

### Task 1: Docs (decisions + capped recall section)

**Files:**
- Create: `docs/decisions.md`
- Modify: `docs/learn/eval-metrics.md`

- [ ] **Step 1:** `docs/decisions.md` records: duplicate pairs keep the highest label (14 conflicts); unjudged = gain 0; linear gains 2/1/0; skipping is per metric, not per query.
- [ ] **Step 2:** Add a "Capped recall" section to the learn doc: `hits / min(k, |relevant|)`, why (Recall@100 max is 100/173 = 58% for a query with 173 relevant), and a hand example (relevant {A,B,D}, ranking A,B, k=2: plain 2/3 = 0.667, capped 2/2 = 1.0).
- [ ] **Step 3:** Commit `docs: decisions and capped recall`.

### Task 2: Metrics

**Files:**
- Create: `src/searchit/eval/__init__.py`, `src/searchit/eval/metrics.py`
- Test: `tests/test_metrics.py`

**Interfaces:**
- Produces:
  - `relevant_ids(gains: dict[int, int], min_gain: int = 1) -> set[int]`
  - `recall_at_k(ranked: list[int], relevant: set[int], k: int) -> float | None`
  - `recall_capped_at_k(ranked, relevant, k) -> float | None`
  - `ndcg_at_k(ranked: list[int], gains: dict[int, int], k: int) -> float | None`
  - `mean_skipping_none(values: Iterable[float | None]) -> float | None`

- [ ] **Step 1: Failing tests** (fixture: gains `{A:2, B:1, C:0, D:1}` with A..D = 1..4, ranking `[C, A, B]`):
  - `test_recall_at_k`: `[C,A,B]`, relevant `{A,B,D}`, k=3 → `2/3`; Exact only (`min_gain=2`) → `1.0`.
  - `test_recall_capped`: `[A,B]`, `{A,B,D}`, k=2 → plain `2/3`, capped `1.0`; k=3 with `[C,A,B]` → both `2/3`.
  - `test_ndcg_at_k`: `[C,A,B]` → `approx(0.5627, abs=1e-3)`; `[A,B,C]` → `approx(0.8403, abs=1e-3)`; perfect `[A,B,D]` → `1.0`.
  - `test_unjudged_counts_as_zero`: ranking `[99, A, B]` equals ranking `[C, A, B]` for NDCG.
  - `test_short_list`: `ndcg_at_k([A], gains, 10)` and `recall_at_k([A], {A,B,D}, 10)` do not raise.
  - `test_no_relevant_is_none`: empty relevant set → recall and capped `None`; all-zero gains → ndcg `None`.
  - `test_mean_skipping_none`: `[1.0, None, 0.5]` → `0.75`; all `None` → `None`.
- [ ] **Step 2:** Run `uv run pytest tests/test_metrics.py -v`; expect FAIL (import error).
- [ ] **Step 3:** Implement the five functions. NDCG: discount `1/log2(rank+1)`, ideal = gains sorted descending, `None` if ideal DCG is 0.
- [ ] **Step 4:** Run tests; expect PASS. Run `uv run ruff check`.
- [ ] **Step 5:** Commit `add recall and ndcg metrics`.

### Task 3: Query folds

**Files:**
- Create: `src/searchit/eval/split.py`
- Test: `tests/test_split.py`

**Interfaces:**
- Produces: `query_folds(query_ids: Sequence[int], n: int = 5, seed: int = 0) -> list[tuple[list[int], list[int]]]` returning `(train, test)` per fold.

- [ ] **Step 1: Failing tests:** 480 ids → 5 folds, test sizes all 96; each id is in exactly one test set; train and test disjoint in every fold and together cover all ids; same seed → identical folds, different seed → different; 7 ids with n=5 → still disjoint and covering.
- [ ] **Step 2:** Run; expect FAIL.
- [ ] **Step 3:** Implement: `numpy.random.default_rng(seed).permutation`, `numpy.array_split` into `n` groups; return plain `int` lists.
- [ ] **Step 4:** Run; expect PASS; ruff.
- [ ] **Step 5:** Commit `add 5-fold split by query`.

### Task 4: Data loading

**Files:**
- Create: `src/searchit/data.py`
- Test: `tests/test_data.py`

**Interfaces:**
- Produces:
  - `GAINS = {"Exact": 2, "Partial": 1, "Irrelevant": 0}`
  - `load_products(raw_dir: Path = RAW_DIR) -> pd.DataFrame`, `load_queries(...)`, `load_labels(...)` (tab-separated; labels have an added `gain` column and one row per (query_id, product_id), highest gain kept)
  - `gains_by_query(labels: pd.DataFrame) -> dict[int, dict[int, int]]`
- Consumes: `RAW_DIR = Path(__file__).resolve().parents[2] / "data" / "raw"`

- [ ] **Step 1: Failing tests** (tiny tab files in `tmp_path`): files are read as tab-separated; a pair labeled Partial then Exact keeps Exact (gain 2); `gains_by_query` returns `{query_id: {product_id: gain}}`.
- [ ] **Step 2:** Run; expect FAIL.
- [ ] **Step 3:** Implement with `pd.read_csv(sep="\t")`; dedupe by sorting on gain and `drop_duplicates(["query_id", "product_id"])`.
- [ ] **Step 4:** Run; expect PASS; ruff. Smoke check on real data: 233,448 rows minus 1,575 repeats = 231,873 labels.
- [ ] **Step 5:** Commit `add data loading`.

### Task 5: CI

**Files:**
- Create: `.github/workflows/ci.yml`

- [ ] **Step 1:** Workflow on `push` and `pull_request`: checkout, `astral-sh/setup-uv`, `uv sync`, `uv run ruff check`, `uv run pytest`.
- [ ] **Step 2:** Locally run the same ruff and pytest commands; expect pass.
- [ ] **Step 3:** Commit `add CI`.
