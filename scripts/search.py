import argparse
import time

import numpy as np

from searchit.rerank import read_fold, read_texts
from searchit.serve import EXPORT, SHIPPED_FOLD, load_searcher

DEMO = ["salon chair", "3/4 size mattress"]


def steps_text(times):
    parts = ", ".join(f"{name} {seconds * 1000:.0f} ms" for name, seconds in times.items())
    return f"{parts}; total {sum(times.values()) * 1000:.0f} ms"


def main():
    parser = argparse.ArgumentParser(description="Search the catalogue.")
    parser.add_argument("queries", nargs="*", default=DEMO)
    args = parser.parse_args()
    texts = read_texts(EXPORT)[0]
    never_seen = {texts[str(r["query_id"])] for r in read_fold(EXPORT, SHIPPED_FOLD)["test"]}
    start = time.perf_counter()
    searcher = load_searcher()
    print(f"loaded in {time.perf_counter() - start:.0f} s")
    sample = list(texts.values())
    runs = [searcher.search(sample[i])[1] for i in np.random.default_rng(0).choice(len(sample), 31, replace=False)][1:]
    print("median over 30 searches: " + steps_text({name: float(np.median([r[name] for r in runs])) for name in runs[0]}))
    for query in args.queries:
        found, times = searcher.search(query)
        print(f"\n{query!r} ({'never seen by the model' if query in never_seen else 'not marked as unseen'})")
        for place, r in enumerate(found, start=1):
            print(f"{place:2d}. {r['score']:.2f}  {r['name']}  [{r['class']}]")
        print(steps_text(times))


if __name__ == "__main__":
    main()
