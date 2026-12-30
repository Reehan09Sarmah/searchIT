import numpy as np

from searchit.eval.metrics import ndcg_at_k

GIBBS_STEPS = 200


def with_blanks(human, blanks, values):
    filled = {query_id: dict(gains) for query_id, gains in human.items()}
    for (query_id, product_id), value in zip(blanks, values, strict=True):
        filled[query_id].setdefault(product_id, int(value))
    return filled


def ndcg_scores(ranked, gains, k=10):
    return {query_id: ndcg_at_k(ids, gains[query_id], k) for query_id, ids in ranked.items()}


def confusion_counts(human, judge):
    table = np.zeros((3, 3), dtype=int)
    np.add.at(table, (np.asarray(human), np.asarray(judge)), 1)
    return table


def label_chances(error_rates, mix):
    joint = error_rates * mix[:, None]
    return joint / joint.sum(axis=0)


def redraw_labels(exam_table, answers, rng, steps=GIBBS_STEPS):
    error_rates = np.array([rng.dirichlet(row + 1) for row in exam_table])
    answer_counts = np.bincount(answers, minlength=3)
    mix = np.full(3, 1 / 3)
    for _ in range(steps):
        chances = label_chances(error_rates, mix)
        labels = sum(rng.multinomial(answer_counts[j], chances[:, j]) for j in range(3))
        mix = rng.dirichlet(labels + 1)
    limits = label_chances(error_rates, mix).cumsum(axis=0)[:, answers]
    return np.minimum((rng.random(len(answers)) > limits).sum(axis=0), 2), mix


def missing_labels(top, gains):
    return sorted({(q, p) for ranked in top.values() for q, ids in ranked.items() for p in ids if p not in gains.get(q, {})})


def redraw_gains(top, human, scores, blanks, answers, table, pairs, redraws=1000, seed=0):
    rng = np.random.default_rng(seed)
    touched = {q for q, _ in blanks}
    part = {name: {q: ids for q, ids in ranked.items() if q in touched} for name, ranked in top.items()}
    fixed = {pair: [scores[pair[0]][q] - scores[pair[1]][q] for q in human
                    if q not in touched and scores[pair[1]][q] is not None] for pair in pairs}
    gains, mixes = {pair: [] for pair in pairs}, []
    for _ in range(redraws):
        labels, mix = redraw_labels(table, answers, rng)
        filled = with_blanks({q: human.get(q, {}) for q in touched}, blanks, labels)
        drawn = {name: ndcg_scores(part[name], filled) for name in {name for pair in pairs for name in pair}}
        for new, old in pairs:
            changed = [drawn[new][q] - drawn[old][q] for q in touched if drawn[old][q] is not None]
            gains[new, old].append(np.mean(fixed[new, old] + changed))
        mixes.append(mix)
    return gains, mixes
