# Ranker v2 Implementation Plan

**Goal:** Stop grammar words from counting in the overlap features and add `query_length`; adopt only if it beats v1 by the pre-registered rule.

**Spec:** `docs/learn/ranker-v2.md`, `docs/decisions.md` (ranker v2 rows; the amendments replace the stop list and the adoption rule).

### Tasks
1. `searchit/features.py`: `STOP_WORDS`, `overlap_features_v2`, `add_v2_features`, `FEATURES_V2`. v1 features and `shortlist.csv` stay as they are. Tests in `tests/test_features.py`.
2. `scripts/train_ranker.py --version v2`: output in `data/ranker_v2`, paired v2 minus v1 (decides), with and without stop-word queries (information only).
3. The user runs the full training. Then results, the five v1 loss queries with v2, `docs/decisions.md`, push.
