from math import log2


def relevant_ids(gains, min_gain=1):
    return {pid for pid, gain in gains.items() if gain >= min_gain}


def _hits(ranked, relevant, k):
    return sum(1 for pid in ranked[:k] if pid in relevant)


def recall_at_k(ranked, relevant, k):
    if not relevant:
        return None
    return _hits(ranked, relevant, k) / len(relevant)


def recall_capped_at_k(ranked, relevant, k):
    if not relevant:
        return None
    return _hits(ranked, relevant, k) / min(k, len(relevant))


def _dcg(values):
    return sum(value / log2(rank + 2) for rank, value in enumerate(values))


def ndcg_at_k(ranked, gains, k):
    ideal = _dcg(sorted(gains.values(), reverse=True)[:k])
    if ideal == 0:
        return None
    return _dcg([gains.get(pid, 0) for pid in ranked[:k]]) / ideal


def mean_skipping_none(values):
    kept = [value for value in values if value is not None]
    return sum(kept) / len(kept) if kept else None
