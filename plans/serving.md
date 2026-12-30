# Serving Implementation Plan

**Goal:** Ship the fold 1 reranker as `search(query)` under 0.5 s of reranking.

**Spec:** `docs/learn/serving.md`, `docs/decisions.md` (Serving rows).

### Tasks (all done)
1. `scripts/setup_models.py`: unzip the five models, check they match their saved scores.
2. `scripts/time_fast.py`: export to ONNX, 8-bit, time the options in order.
3. `scripts/check_fast.py`: fast against slow on validation searches.
4. `scripts/score_fold1.py blanks`, judge (`run_claude_judge.py serving`), `score_fold1.py score`, once.
5. `src/searchit/serve.py`, `scripts/search.py`, `tests/test_serve.py`.
