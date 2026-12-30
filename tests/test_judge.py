import pandas as pd
import pytest

from searchit.judge import (
    BLIND_FIELDS,
    blind_records,
    linear_weighted_kappa,
    parse_label,
    split_sample,
)


def test_kappa_matches_the_hand_example_in_the_learn_doc():
    assert linear_weighted_kappa([2, 2, 1, 1, 0, 0], [2, 1, 1, 1, 0, 2]) == pytest.approx(0.4)


def test_kappa_is_one_for_perfect_agreement():
    assert linear_weighted_kappa([0, 1, 2], [0, 1, 2]) == 1.0


def test_parse_label_reads_the_json_answer():
    assert parse_label('{"label": "Exact"}') == 2
    assert parse_label('```json\n{"label":"partial"}\n```') == 1
    assert parse_label('{"label": "Irrelevant"}') == 0


def test_parse_label_survives_notes_and_inch_marks():
    assert parse_label('{"asked_for": "48" table", "product_is": "lamp", "label": "Irrelevant"}') == 0


@pytest.mark.parametrize("text", ["", "Exact", '{"label": "Maybe"}', '{"label": '])
def test_parse_label_returns_none_for_anything_else(text):
    assert parse_label(text) is None


def test_split_sample_sizes_labels_and_excluded_queries():
    pool = pd.DataFrame(
        [{"query_id": q, "query": f"q{q}", "product_id": p, "label": p % 3}
         for q in range(400) for p in range(3)]
    )
    practice, exam = split_sample(pool, excluded={"q0"}, seed=0)
    assert practice.label.value_counts().to_dict() == {2: 34, 1: 33, 0: 33}
    assert exam.label.value_counts().to_dict() == {0: 67, 1: 67, 2: 66}
    both = pd.concat([practice, exam])
    assert not both.duplicated(["query_id", "product_id"]).any()
    assert 0 not in set(both.query_id)
    assert not set(practice.query_id) & set(exam.query_id)


def test_blind_records_hold_only_the_allowed_fields():
    pairs = pd.DataFrame({"query_id": [1, 1], "product_id": [10, 11], "label": [2, None]})
    products = pd.DataFrame({
        "product_id": [10, 11], "product_name": ["red sofa", "lamp"],
        "product_class": ["Sofas", None], "product_description": ["a " * 500, None],
    })
    blind, key = blind_records(pairs, {1: "sofa"}, products, seed=0)
    assert all(tuple(record) == BLIND_FIELDS for record in blind)
    assert not {r["id"] for r in blind} & {"10", "11", 10, 11}
    assert sorted(len(r["description"].split()) for r in blind) == [0, 200]
    assert sorted(key.id) == sorted(r["id"] for r in blind)
