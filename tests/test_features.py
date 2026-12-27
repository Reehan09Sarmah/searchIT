import pandas as pd
import pytest

from searchit.features import (
    FEATURE_GROUPS,
    FEATURE_GROUPS_V2,
    FEATURES,
    FEATURES_V2,
    KEY_COLUMNS,
    STOP_WORDS,
    add_v2_features,
    overlap_features,
    overlap_features_v2,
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


def test_stop_word_list_is_the_recorded_one():
    assert STOP_WORDS == {
        "a", "an", "and", "the", "of", "for", "to", "in", "on",
        "with", "at", "by", "from", "is", "are", "that", "or",
    }


def test_v2_overlap_ignores_grammar_words_but_keeps_product_words():
    query = ["desk", "for", "kids"]
    short, long = ["kids", "desk"], ["kids", "desk", "for", "school"]
    for name in (short, long):
        assert overlap_features_v2(query, name, set(name))[:2] == (1.0, 1.0)
    assert overlap_features_v2(["full", "bed"], ["twin", "bed"], {"twin", "bed"})[0] == 0.5


def test_v2_phrase_is_looked_for_after_removing_grammar_words():
    assert overlap_features_v2(["bed", "with", "trundle"], ["bed", "trundle"], set())[2] == 1.0


def test_v2_adds_only_query_length():
    assert FEATURES_V2 == [*FEATURES, "query_length"]
    assert [n for group in FEATURE_GROUPS_V2.values() for n in group] == [
        *FEATURES[:13], "query_length"
    ]


def test_add_v2_features_changes_only_the_overlap_columns():
    products = pd.DataFrame({
        "product_id": [1], "product_name": ["kids desk for school"], "product_class": ["Desks"],
        "category hierarchy": [""], "product_description": [""], "product_features": [""],
    })
    queries = pd.DataFrame({"query_id": [9], "query": ["desk for kids"]})
    table = pd.DataFrame({
        "query_id": [9], "product_id": [1], "rrf_position": [1],
        "name_overlap": [0.0], "text_overlap": [0.0], "phrase_in_name": [0.0],
    })
    new = add_v2_features(table, products, queries)
    assert new.loc[0, "query_length"] == 2
    assert new.loc[0, "name_overlap"] == 1.0
    assert new.loc[0, "rrf_position"] == 1
    assert table.loc[0, "name_overlap"] == 0.0
