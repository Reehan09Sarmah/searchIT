from searchit.eval.metrics import mean_skipping_none


def best_config(table, query_ids, metric):
    def mean_on_queries(config):
        return mean_skipping_none(table[config][metric].get(q) for q in query_ids)

    return max(table, key=lambda config: (mean_on_queries(config) or 0.0))
