import argparse
import json

from score_fold1 import TOP, all_filled

from searchit.data import gains_by_query, load_labels
from searchit.eval.compare import paired_comparison
from searchit.eval.metrics import mean_skipping_none
from searchit.fill import missing_labels, ndcg_scores
from searchit.honest import choose, first_exact, group, has_exact
from searchit.rerank import read_fold, read_texts
from searchit.serve import EXPORT, SHIPPED_FOLD, load_searcher

DATA = EXPORT.parent
METRICS, VALID = DATA / "honest_metrics.json", DATA / "message_valid.json"


def top10s(path, new, key=None):
    saved = json.loads(path.read_text("utf-8"))
    saved = saved[key] if key else saved
    return {name: {int(q): ids for q, ids in saved[name].items()} for name in ("RRF", new)}


def compared(old, new):
    return {"RRF": mean_skipping_none(old.values()), "reranker": mean_skipping_none(new.values()),
            **paired_comparison(old, new)}


def plain_metrics(top, new, human, filled):
    exact = has_exact({q: human[q] for q in top["RRF"]})
    result = {"searches": len(top["RRF"]), "with an Exact": len(exact), "without": len(top["RRF"]) - len(exact)}
    result["unlabeled first result"] = {n: sum(top[n][q][0] not in human[q] for q in exact) for n in ("RRF", new)}
    for kind, gains in (("original", human), ("filled", filled)):
        assert not missing_labels(top, gains) or kind == "original"
        first = [first_exact(top[n], gains, exact) for n in ("RRF", new)]
        rows = {"first is Exact": {**compared(*first), "count": [int(sum(side.values())) for side in first]}}
        scores = [ndcg_scores(top[n], gains) for n in ("RRF", new)]
        for name, inside in (("NDCG with Exact", True), ("NDCG without", False)):
            rows[name] = compared(*({q: s for q, s in side.items() if (q in exact) == inside} for side in scores))
        result[kind] = rows
    return result


def metrics():
    human = gains_by_query(load_labels())
    filled = all_filled(human)
    result = {
        "all 480, full reranker": plain_metrics(top10s(DATA / "scores.json", "fine-tuned", "top10"), "fine-tuned", human, filled),
        "fold 1's 96, shipped fast": plain_metrics(top10s(TOP, "fast"), "fast", human, filled),
    }
    METRICS.write_text(json.dumps(result, indent=1), encoding="utf-8")
    print(json.dumps(result, indent=1))


def message_rows(part, human):
    searcher, queries = load_searcher(), read_texts(EXPORT)[0]
    for r in read_fold(EXPORT, SHIPPED_FOLD)[part]:
        q, query = r["query_id"], queries[str(r["query_id"])]
        assert searcher.candidates(query, {}) == r["ids"], f"live RRF list differs: {query}"
        found = searcher.search(query)[0]
        yield group([f["product_id"] for f in found], human[q]), found[0]["score"]


def validate():
    if VALID.exists():
        raise SystemExit(f"Already run once: {VALID}")
    result = choose(list(message_rows("valid", gains_by_query(load_labels()))))
    VALID.write_text(json.dumps(result, indent=1), encoding="utf-8")
    print(json.dumps(result, indent=1))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("step", choices=["metrics", "validate"])
    {"metrics": metrics, "validate": validate}[parser.parse_args().step]()
