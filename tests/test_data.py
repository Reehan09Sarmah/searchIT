from searchit.data import gains_by_query, load_labels, load_queries


def write(path, text):
    path.write_text(text.replace(" | ", "\t"), encoding="utf-8")


def test_labels_are_tab_separated_with_gain(tmp_path):
    write(tmp_path / "label.csv", "id | query_id | product_id | label\n0 | 1 | 10 | Exact\n1 | 1 | 11 | Irrelevant\n")
    labels = load_labels(tmp_path)
    assert sorted(labels["gain"]) == [0, 2]


def test_duplicate_pair_keeps_highest_label(tmp_path):
    write(tmp_path / "label.csv", "id | query_id | product_id | label\n0 | 1 | 10 | Partial\n1 | 1 | 10 | Exact\n")
    labels = load_labels(tmp_path)
    assert len(labels) == 1
    assert labels["gain"].iloc[0] == 2


def test_gains_by_query(tmp_path):
    write(tmp_path / "label.csv", "id | query_id | product_id | label\n0 | 1 | 10 | Exact\n1 | 1 | 11 | Partial\n2 | 2 | 10 | Irrelevant\n")
    assert gains_by_query(load_labels(tmp_path)) == {1: {10: 2, 11: 1}, 2: {10: 0}}


def test_queries_are_tab_separated(tmp_path):
    write(tmp_path / "query.csv", "query_id | query | query_class\n0 | salon chair | Massage Chairs\n")
    assert load_queries(tmp_path)["query"].iloc[0] == "salon chair"
