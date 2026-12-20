import pytest

from searchit.features import (
    FEATURE_GROUPS,
    FEATURES,
    KEY_COLUMNS,
    overlap_features,
    rank_map,
    rrf_score,
)
from searchit.hybrid import fuse

FORBIDDEN = ("query_class", "query_id", "label", "gain", "judged")


def test_feature_list_is_the_written_allowlist():
    assert len(FEATURES) == 13
    assert len(set(FEATURES)) == 13
    assert [n for group in FEATURE_GROUPS.values() for n in group] == FEATURES


def test_no_feature_is_built_from_labels_or_the_query_class():
    for name in FEATURES:
        assert not any(word in name for word in FORBIDDEN)
    assert not set(FEATURES) & set(KEY_COLUMNS)


def test_rank_map_starts_at_one():
    assert rank_map([7, 3, 9]) == {7: 1, 3: 2, 9: 3}


def test_rrf_score_matches_the_hand_example_in_the_learn_doc():
    assert rrf_score(1, 2, 60, 1.0) == pytest.approx(0.032522, abs=1e-6)
    assert rrf_score(4, None, 60, 1.0) == pytest.approx(1 / 64)
    assert rrf_score(None, 3, 60, 0.5) == pytest.approx(0.5 / 63)


def test_rrf_score_order_equals_the_fused_order():
    bm25, dense = [1, 2, 3, 4], [3, 1, 5, 2]
    rb, rd = rank_map(bm25), rank_map(dense)
    scores = {p: rrf_score(rb.get(p), rd.get(p), 60, 0.75) for p in set(bm25) | set(dense)}
    assert sorted(scores, key=lambda p: (-scores[p], p)) == fuse(bm25, dense, 60, 0.75)


def test_overlap_counts_share_of_query_words_and_the_phrase():
    name = ["oriental", "area", "rug"]
    assert overlap_features(["oriental", "rug"], name, {"oriental", "rug", "wool"}) == (1.0, 1.0, 0.0)
    assert overlap_features(["area", "rug"], name, {"area", "rug"}) == (1.0, 1.0, 1.0)
    assert overlap_features(["oriental", "vanity"], name, {"oriental", "rug"}) == (0.5, 0.5, 0.0)


def test_overlap_of_an_empty_query_is_zero():
    assert overlap_features([], ["rug"], {"rug"}) == (0.0, 0.0, 0.0)
