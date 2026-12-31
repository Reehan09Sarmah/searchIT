from collections import Counter

EXACT = 2
MIN_NONE = 15


def has_exact(gains):
    return {query_id for query_id, by_product in gains.items() if EXACT in by_product.values()}


def first_exact(ranked, gains, queries):
    return {q: float(gains[q].get(ids[0]) == EXACT) for q, ids in ranked.items() if q in queries}


def group(ids, gains):
    if any(gains.get(p) == EXACT for p in ids):
        return "exact"
    return "unknown" if any(p not in gains for p in ids) else "none"


def cutoff(exact_scores):
    return sorted(exact_scores)[len(exact_scores) // 10]


def judge_cutoff(rows, cut):
    seen = Counter((name, score < cut) for name, score in rows)
    wrong, right, missed = seen["exact", True], seen["none", True], seen["none", False]
    exact = wrong + seen["exact", False]
    return {
        "right": right, "wrong": wrong, "missed": missed, "quiet": seen["exact", False],
        "unknown warned": seen["unknown", True], "unknown quiet": seen["unknown", False],
        "wrong share": wrong / exact if exact else None,
        "caught": right / (right + missed) if right + missed else None,
        "warnings right": right / (right + wrong) if right + wrong else None,
    }


def choose(rows):
    counts = Counter(name for name, _ in rows)
    groups = {name: counts[name] for name in ("exact", "none", "unknown")}
    if groups["none"] < MIN_NONE:
        return {"groups": groups, "keep": False, "why": f"fewer than {MIN_NONE} searches with no Exact"}
    cut = cutoff([score for name, score in rows if name == "exact"])
    result = judge_cutoff(rows, cut)
    keep = result["warnings right"] is not None and result["caught"] >= 0.3 and result["warnings right"] >= 0.6
    return {"groups": groups, "cutoff": cut, **result, "keep": keep, "why": "catch 30% and 60% right"}
