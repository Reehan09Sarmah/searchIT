import sentence_transformers

from searchit.dense import load_model
from searchit.honest import choose, cutoff, first_exact, group, has_exact, judge_cutoff


def test_first_exact_counts_only_searches_that_have_one():
    gains = {1: {10: 2, 11: 0}, 2: {20: 1}, 3: {30: 2}}
    ranked = {1: [10, 11], 2: [20], 3: [31, 30]}
    assert first_exact(ranked, gains, has_exact(gains)) == {1: 1.0, 3: 0.0}


def test_group():
    gains = {1: 2, 2: 1, 3: 0}
    assert group([9, 1], gains) == "exact"
    assert group([2, 9], gains) == "unknown"
    assert group([2, 3], gains) == "none"


def test_cutoff_warns_on_at_most_a_tenth_even_with_ties():
    scores = [i / 100 for i in range(30)]
    assert sum(s < cutoff(scores) for s in scores) == 3
    tied = [0.5] * 25 + [0.9] * 5
    assert sum(s < cutoff(tied) for s in tied) == 0


def test_judge_cutoff_counts():
    rows = [("exact", 0.9), ("exact", 0.9), ("exact", 0.5), ("none", 0.4), ("none", 0.4), ("none", 0.8), ("unknown", 0.1)]
    result = judge_cutoff(rows, 0.6)
    assert (result["right"], result["wrong"], result["missed"], result["unknown warned"]) == (2, 1, 1, 1)
    assert result["wrong share"] == 1 / 3 and result["caught"] == 2 / 3 and result["warnings right"] == 2 / 3


def test_choose_needs_fifteen_searches_with_no_exact():
    few = [("exact", 0.9)] * 20 + [("none", 0.1)] * 14
    assert not choose(few)["keep"] and "cutoff" not in choose(few)
    enough = choose([("exact", 0.9)] * 20 + [("none", 0.1)] * 15)
    assert enough["keep"] and enough["cutoff"] == 0.9


def test_load_model_goes_online_only_when_not_cached(monkeypatch):
    calls = []

    class Fake:
        def __init__(self, name, **options):
            calls.append(options.get("local_files_only", False))
            if name == "missing" and options.get("local_files_only"):
                raise OSError("not cached")

    monkeypatch.setattr(sentence_transformers, "SentenceTransformer", Fake)
    load_model("cached")
    load_model("missing")
    assert calls == [True, True, False]
