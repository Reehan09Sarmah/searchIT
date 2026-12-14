import numpy as np


def paired_comparison(scores_a, scores_b, n_boot=10000, seed=0, tol=1e-9):
    ids = [q for q in scores_a if scores_a[q] is not None and scores_b.get(q) is not None]
    diffs = np.array([scores_b[q] - scores_a[q] for q in ids])
    boot = np.random.default_rng(seed).integers(0, len(diffs), (n_boot, len(diffs)))
    means = diffs[boot].mean(axis=1)
    return {
        "n": len(diffs),
        "mean_diff": float(diffs.mean()),
        "improved": float((diffs > tol).mean()),
        "worse": float((diffs < -tol).mean()),
        "same": float((np.abs(diffs) <= tol).mean()),
        "ci_low": float(np.percentile(means, 2.5)),
        "ci_high": float(np.percentile(means, 97.5)),
    }
