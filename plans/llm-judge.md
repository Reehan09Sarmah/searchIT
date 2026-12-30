# LLM Judge Implementation Plan

**Goal:** Label the unlabeled top-10 pairs for evaluation only, if a judge passes the trust check.

**Spec:** `docs/learn/llm-judge.md`, `docs/decisions.md` (LLM judge rows, amendments included).

### Tasks
1. Done: `searchit/judge.py`, `scripts/make_judge_files.py` (blind file, key, practice ids, backup folder), `configs/judge_prompt.txt`, `notebooks/colab_llm_judge.ipynb` (practice pairs only), `scripts/score_judge.py`.
2. User runs the notebook; score the practice pairs; adjust the prompt (at most 5 versions).
3. Backup judge once with the final prompt; pick Qwen or backup.
4. STOP until the user has seen the practice results. Then: exam 200 once, kappa, lean table, the unlabeled pairs, filled scores, 1,000 redraws.
5. Done: prompt v4 frozen, exam passed once (kappa 0.763), blanks filled (`scripts/fill_blanks.py`), gain unproven.
