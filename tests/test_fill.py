import numpy as np
import pytest

from searchit.fill import (
    confusion_counts,
    label_chances,
    missing_labels,
    ndcg_scores,
    redraw_gains,
    redraw_labels,
    with_blanks,
)


def test_with_blanks_never_replaces_a_human_label():
    human = {1: {10: 0}}
    assert with_blanks(human, [(1, 10), (1, 11)], [2, 1]) == {1: {10: 0, 11: 1}}
    assert human == {1: {10: 0}}


def test_ideal_ranking_is_recomputed_with_the_filled_labels():
    ranked = {1: [10, 11]}
    assert ndcg_scores(ranked, {1: {10: 1}})[1] == 1.0
    assert ndcg_scores(ranked, with_blanks({1: {10: 1}}, [(1, 11)], [2]))[1] < 1.0


def test_label_chances_match_the_hand_example_in_the_learn_doc():
    chances = label_chances(np.array([[0.7, 0.3], [0.1, 0.9]]), np.array([0.75, 0.25]))
    assert chances[1, 1] == pytest.approx(0.5)


def test_redraw_finds_the_true_mix_of_an_unbalanced_pool():
    rng = np.random.default_rng(0)
    rates = np.array([[0.6, 0.3, 0.1], [0.1, 0.8, 0.1], [0.0, 0.1, 0.9]])
    truth = rng.choice(3, size=20000, p=[0.7, 0.2, 0.1])
    answers = np.array([rng.choice(3, p=rates[t]) for t in truth])
    labels, mix = redraw_labels((rates * 5000).astype(int), answers, rng)
    assert mix == pytest.approx([0.7, 0.2, 0.1], abs=0.04)
    assert np.bincount(labels) / len(labels) == pytest.approx([0.7, 0.2, 0.1], abs=0.04)


def test_confusion_counts_has_human_rows_and_judge_columns():
    assert confusion_counts([0, 0, 2], [1, 1, 2]).tolist() == [[0, 2, 0], [0, 0, 0], [0, 0, 1]]


def test_missing_labels_lists_every_unlabeled_top10_pair():
    top = {"a": {1: [10, 11]}, "b": {1: [11, 12], 2: [20]}}
    assert missing_labels(top, {1: {10: 2}}) == [(1, 11), (1, 12), (2, 20)]


def test_redraws_of_a_system_against_itself_are_zero():
    ranked = {1: [10, 11], 2: [20]}
    top, human = {"a": ranked, "b": ranked}, {1: {10: 2}, 2: {20: 1}}
    scores = {name: ndcg_scores(r, with_blanks(human, [(1, 11)], [1])) for name, r in top.items()}
    gains, _ = redraw_gains(top, human, scores, [(1, 11)], np.array([1]), np.eye(3, dtype=int) * 5, [("a", "b")], 5)
    assert gains["a", "b"] == [0.0] * 5
