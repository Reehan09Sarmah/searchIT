import torch

from searchit.rerank import (
    choose,
    lambda_loss,
    merged_order,
    order_by_score,
    split_records,
    valid_score,
)

TOP = {1: [10, 11, 12], 2: [20, 21, 22], 3: [30, 31, 32]}
GAINS = {1: {10: 2, 11: 1}, 2: {20: 1, 22: 0}, 3: {31: 2, 99: 1}}


def test_no_test_labels_reach_a_folds_files():
    parts = split_records(TOP, GAINS, [1], [2], [3])
    assert [r["query_id"] for part in ("train", "valid") for r in parts[part]] == [1, 2]
    assert parts["test"] == [{"query_id": 3, "ids": [30, 31, 32]}]
    changed = {**GAINS, 3: {30: 0, 31: 0, 32: 2}}
    assert split_records(TOP, changed, [1], [2], [3]) == parts


def test_training_leaves_unlabeled_out_but_validation_keeps_them():
    parts = split_records(TOP, GAINS, [1], [2], [3])
    assert parts["train"] == [{"query_id": 1, "ids": [10, 11], "labels": [2, 1]}]
    assert parts["valid"][0]["labels"] == [1, None, 0]


def test_ties_keep_rrf_order():
    assert order_by_score([5, 3, 4], [1.0, 1.0, 1.0]) == [5, 3, 4]
    assert merged_order([9, 2], [0.0, 1.0]) == [9, 2]


def test_merge_matches_the_hand_example():
    scores = [0.1, 0.9, 0.5]
    assert order_by_score(["A", "B", "C"], scores) == ["B", "C", "A"]
    assert merged_order(["A", "B", "C"], scores) == ["B", "A", "C"]


def test_validation_drops_unlabeled_after_ordering():
    record = {"query_id": 1, "ids": [10, 11, 12], "gains": {"10": 2, "11": 1}}
    assert valid_score([record], {1: [2.0, 1.0, 3.0]}, "alone") == 1.0
    assert valid_score([record], {1: [1.0, 2.0, 0.0]}, "alone") < 1.0


def test_choice_breaks_ties_the_registered_way():
    base = {"loss": "listwise", "epochs": 2, "order": "merged", "valid": 0.5}
    simpler = {**base, "order": "alone"}
    assert choose([base, simpler]) is simpler
    assert choose([simpler, {**simpler, "loss": "pointwise"}])["loss"] == "pointwise"
    assert choose([simpler, {**simpler, "epochs": 1}])["epochs"] == 1
    assert choose([simpler, {**base, "valid": 0.6}])["valid"] == 0.6


def test_lambda_loss_rewards_the_right_order():
    gains = torch.tensor([2.0, 1.0, 0.0])
    assert lambda_loss(torch.tensor([3.0, 2.0, 1.0]), gains) < lambda_loss(torch.tensor([1.0, 2.0, 3.0]), gains)


def test_lambda_loss_with_one_label_kind_is_zero_with_clean_gradient():
    for gain in (0.0, 1.0):
        scores = torch.tensor([1.0, 2.0], requires_grad=True)
        value = lambda_loss(scores, torch.tensor([gain, gain]))
        value.backward()
        assert value.item() == 0 and torch.equal(scores.grad, torch.zeros(2))
