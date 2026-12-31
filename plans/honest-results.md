# Honest results: plan (done)

1. Load the dense model from the local folder first (`src/searchit/dense.py`).
2. Plain metrics from saved top 10s (`scripts/honest_results.py metrics`).
3. Choose the message cut-off on fold 1's validation searches (`... validate`, run once).
   Result: too few searches with no Exact, so the message is left out.
