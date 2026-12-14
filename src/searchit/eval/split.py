import numpy as np


def query_folds(query_ids, n=5, seed=0):
    shuffled = np.random.default_rng(seed).permutation(list(query_ids))
    groups = [group.tolist() for group in np.array_split(shuffled, n)]
    return [
        ([qid for j, g in enumerate(groups) if j != i for qid in g], groups[i])
        for i in range(n)
    ]
