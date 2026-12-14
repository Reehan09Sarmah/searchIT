from searchit.eval.split import query_folds

IDS = list(range(480))


def test_five_folds_of_96():
    folds = query_folds(IDS)
    assert len(folds) == 5
    assert all(len(test) == 96 for _, test in folds)


def test_every_query_tested_once():
    tested = [qid for _, test in query_folds(IDS) for qid in test]
    assert sorted(tested) == IDS


def test_train_and_test_never_overlap():
    for train, test in query_folds(IDS):
        assert not set(train) & set(test)
        assert sorted(train + test) == IDS


def test_seed_controls_shuffle():
    assert query_folds(IDS, seed=0) == query_folds(IDS, seed=0)
    assert query_folds(IDS, seed=0) != query_folds(IDS, seed=1)


def test_fewer_queries_than_even_split():
    folds = query_folds(list(range(7)))
    assert sorted(qid for _, test in folds for qid in test) == list(range(7))
    assert all(not set(train) & set(test) for train, test in folds)
