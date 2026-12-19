from searchit.hybrid import fuse, rrf

BM25 = [1, 2, 3, 4]
DENSE = [3, 1, 5, 2]


def test_hand_example_from_the_learn_doc():
    assert rrf([BM25, DENSE], [1, 1], k=60) == [1, 3, 2, 5, 4]


def test_weights_change_who_wins_the_disagreements():
    assert rrf([BM25, DENSE], [1, 0.5], k=60) == [1, 3, 2, 4, 5]


def test_equal_scores_are_ordered_by_product_id():
    assert rrf([[7], [3]], [1, 1]) == [3, 7]


def test_empty_list_leaves_the_other_unchanged():
    assert rrf([[], [4, 9, 2]], [1, 1]) == [4, 9, 2]


def test_fuse_cuts_to_depth():
    assert fuse(BM25, DENSE, depth=3) == [1, 3, 2]
