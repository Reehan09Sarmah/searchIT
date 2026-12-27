import argparse
import json
import time

import lightgbm as lgb
import numpy as np
from tqdm import tqdm

from searchit.bm25 import tokenize
from searchit.data import gains_by_query, load_labels, load_products, load_queries
from searchit.dense import ROOT
from searchit.eval.compare import paired_comparison
from searchit.eval.metrics import mean_skipping_none
from searchit.eval.split import query_folds
from searchit.features import (
    FEATURE_GROUPS,
    FEATURE_GROUPS_V2,
    FEATURES,
    FEATURES_PATH,
    FEATURES_V2,
    FEATURES_V2_PATH,
    STOP_WORDS,
    add_v2_features,
    build_features_table,
    load_features,
    save_features,
)
from searchit.ranker import (
    GRID,
    LABEL_GAIN,
    VARIANTS,
    curves,
    fit,
    inner_split,
    ndcg_by_query,
    select_params,
    validation_score,
)

GAINS = gains_by_query(load_labels())
LOG_EVERY = 10
SUMMARY = []
VERSIONS = {"v1": (FEATURES, FEATURE_GROUPS), "v2": (FEATURES_V2, FEATURE_GROUPS_V2)}
V1_RUN = ROOT / "data" / "ranker" / "run.json"
CHOSEN = "ranker, variant chosen on validation"
QUICK_GRID, QUICK_TREES = 2, 60


def say(*parts):
    text = " ".join(str(part) for part in parts)
    print(text)
    SUMMARY.append(text)


class TqdmLogger:
    def info(self, message):
        tqdm.write(message)

    def warning(self, message):
        tqdm.write(f"warning: {message}")


def parse_args():
    parser = argparse.ArgumentParser(description="Train and evaluate the LambdaMART ranker, 5 folds by query.")
    parser.add_argument("--folds", type=int, default=5, help="how many of the 5 folds to run (1 = smoke test)")
    parser.add_argument("--quick", action="store_true", help="2 settings, 60 trees, output to data/ranker*_quick")
    parser.add_argument("--version", choices=VERSIONS, default="v1", help="v2 = stop words ignored, plus query_length")
    return parser.parse_args()


def load_table(version):
    if not FEATURES_PATH.exists():
        tqdm.write("building the features table (once, about a minute)")
        save_features(build_features_table(progress=lambda items: tqdm(items, desc="queries")))
    if version == "v1":
        return load_features()
    if not FEATURES_V2_PATH.exists():
        tqdm.write("building the v2 features table from the v1 table (once)")
        save_features(add_v2_features(load_features(), load_products(), load_queries()), FEATURES_V2_PATH)
    return load_features(FEATURES_V2_PATH)


def importance_share(model, features):
    gains = model.booster_.feature_importance("gain")
    return dict(zip(features, (gains / gains.sum()).tolist(), strict=True))


def run_fold(number, table, features, train_ids, test_ids, grid, trees, out_dir):
    fit_ids, valid_ids = inner_split(train_ids, seed=number)
    fit_frame, valid_frame = (table[table["query_id"].isin(ids)] for ids in (fit_ids, valid_ids))
    test_frame = table[table["query_id"].isin(test_ids)]
    tqdm.write(f"\n=== fold {number + 1}: {len(fit_ids)} fit queries, {len(valid_ids)} validation queries, {len(test_ids)} test queries")
    result = {"fold": number, "variants": {}, "models": {}}
    for variant in VARIANTS:
        tqdm.write(f"--- fold {number + 1}, variant {variant}: searching {len(grid)} settings (quiet), then refitting the best one with logging")
        start = time.perf_counter()
        score, params = select_params(
            fit_frame, valid_frame, features, variant, grid, trees,
            progress=lambda items, variant=variant: tqdm(items, desc=f"settings, variant {variant}", leave=False),
        )
        tqdm.write(f"best settings {params}, validation NDCG@10 {score:.4f} (search took {time.perf_counter() - start:.0f} s)")
        model = fit(fit_frame, valid_frame, features, params, variant, [lgb.log_evaluation(LOG_EVERY)], trees, verbose=True)
        model.booster_.save_model(str(out_dir / f"fold{number}_{variant}.txt"))
        result["models"][variant] = model
        result["variants"][variant] = {
            "params": params, "valid_ndcg10": validation_score(model), "best_iteration": int(model.best_iteration_),
            "curves": curves(model), "test_scores": ndcg_by_query(test_frame, model.predict(test_frame[features]), GAINS),
        }
    best = max(VARIANTS, key=lambda v: result["variants"][v]["valid_ndcg10"])
    result.update(chosen=best, importance=importance_share(result["models"][best], features), test_frame=test_frame,
                  fit_frame=fit_frame, valid_frame=valid_frame, test_ids=list(test_ids))
    tqdm.write(f"fold {number + 1}: chosen variant {best} (validation NDCG@10 A {result['variants']['A']['valid_ndcg10']:.4f}, "
               f"B {result['variants']['B']['valid_ndcg10']:.4f})")
    return result


def ablate(fold, trees, all_features, groups):
    chosen = fold["chosen"]
    params = fold["variants"][chosen]["params"]
    scores = {}
    for group, members in groups.items():
        features = [f for f in all_features if f not in members]
        model = fit(fold["fit_frame"], fold["valid_frame"], features, params, chosen, n_estimators=trees)
        scores[group] = ndcg_by_query(fold["test_frame"], model.predict(fold["test_frame"][features]), GAINS)
    return scores


def fold_mean_std(scores, folds):
    per_fold = [mean_skipping_none(scores.get(q) for q in test) for _, test in folds]
    return f"{np.mean(per_fold):.3f} ± {np.std(per_fold):.3f}"


def paired_line(label, a, b):
    r = paired_comparison(a, b)
    return (f"| {label} | {r['mean_diff']:+.4f} | [{r['ci_low']:+.4f}, {r['ci_high']:+.4f}] "
            f"| {r['improved']:.1%} | {r['worse']:.1%} | {r['same']:.1%} |"), r


def merge(per_fold_scores):
    merged = {}
    for scores in per_fold_scores:
        merged.update(scores)
    return merged


def compare_with_v1(scores):
    """Pre-registered v2 rule: paired v2 minus v1 interval above zero. Stop-word queries: information only."""
    saved = json.loads(V1_RUN.read_text(encoding="utf-8"))["scores"][CHOSEN]
    v1 = {q: saved[str(q)] for q in scores}
    queries = load_queries()
    stopped = {q for q, t in zip(queries["query_id"], queries["query"], strict=True) if STOP_WORDS & set(tokenize(t))}
    say("\nv2 against v1 (the current ranker)")
    say("| comparison (second minus first) | mean diff | 95% CI | improved | worse | same |\n|---|---|---|---|---|---|")
    line, r = paired_line(f"v2 minus v1, all {len(scores)} queries (decides)", v1, scores)
    say(line)
    for label, keep in (("with stop words", True), ("without stop words", False)):
        ids = [q for q in scores if (q in stopped) is keep]
        if ids:
            subset = paired_line(f"v2 minus v1, {len(ids)} queries {label} (information only)",
                                 {q: v1[q] for q in ids}, {q: scores[q] for q in ids})[0]
            say(subset)
    adopt = r["ci_low"] > 0
    say(f"\nadoption rule for v2: CI low {r['ci_low']:+.4f} > 0 -> {'ADOPT v2' if adopt else 'KEEP v1'}")
    return adopt


def main():
    args = parse_args()
    features, groups = VERSIONS[args.version]
    name = "ranker" if args.version == "v1" else f"ranker_{args.version}"
    out_dir = ROOT / "data" / (f"{name}_quick" if args.quick else name)
    out_dir.mkdir(parents=True, exist_ok=True)
    lgb.register_logger(TqdmLogger())
    table = load_table(args.version)
    folds = query_folds(sorted(GAINS))[: args.folds]
    grid, trees = (GRID[:QUICK_GRID], QUICK_TREES) if args.quick else (GRID, None)
    tqdm.write(f"features ({args.version}): {features}\nlabel_gain = {LABEL_GAIN}; settings per variant: {len(grid)}; trees: {trees or 'up to 500'}")

    results = []
    for number, (train_ids, test_ids) in enumerate(tqdm(folds, desc="folds")):
        results.append(run_fold(number, table, features, train_ids, test_ids, grid, trees, out_dir))
    ablation = {group: [] for group in groups}
    for fold in tqdm(results, desc="ablation (folds)"):
        for group, scores in ablate(fold, trees, features, groups).items():
            ablation[group].append(scores)

    systems = {
        "RRF order (the hybrid)": merge(ndcg_by_query(r["test_frame"], -r["test_frame"]["rrf_position"], GAINS) for r in results),
        "BM25 score order": merge(ndcg_by_query(r["test_frame"], r["test_frame"]["bm25_score"], GAINS) for r in results),
        "dense score order": merge(ndcg_by_query(r["test_frame"], r["test_frame"]["dense_score"], GAINS) for r in results),
        "ranker, variant A (unjudged = 0)": merge(r["variants"]["A"]["test_scores"] for r in results),
        "ranker, variant B (judged rows only)": merge(r["variants"]["B"]["test_scores"] for r in results),
        "**ranker, variant chosen on validation**": merge(r["variants"][r["chosen"]]["test_scores"] for r in results),
    }
    used = folds
    say(f"\nlabel_gain = {LABEL_GAIN} (confirmed from the model parameters: "
          f"{results[0]['models']['A'].get_params()['label_gain']})")
    say("\n| system | NDCG@10 (mean ± std over folds) |\n|---|---|")
    for name, scores in systems.items():
        say(f"| {name} | {fold_mean_std(scores, used)} |")
    say("\nchosen per fold:", [(r["chosen"], r["variants"][r["chosen"]]["params"], r["variants"][r["chosen"]]["best_iteration"]) for r in results])

    names = list(systems)
    rrf, ranker, a, b = (systems[names[i]] for i in (0, 5, 3, 4))
    say("\npaired, per query, NDCG@10 (95% bootstrap interval)")
    say("| comparison (second minus first) | mean diff | 95% CI | improved | worse | same |\n|---|---|---|---|---|---|")
    lines = [paired_line("ranker (chosen) minus RRF order", rrf, ranker), paired_line("variant A minus RRF order", rrf, a),
             paired_line("variant B minus RRF order", rrf, b), paired_line("variant B minus variant A", a, b),
             paired_line("ranker (chosen) minus dense score order", systems[names[2]], ranker),
             paired_line("ranker (chosen) minus BM25 score order", systems[names[1]], ranker)]
    say("\n".join(line for line, _ in lines))
    r = lines[0][1]
    adopt = r["ci_low"] > 0 and r["mean_diff"] >= 0.01
    if args.version == "v1":
        say(f"\nadoption rule: CI low {r['ci_low']:+.4f} > 0 and mean gain {r['mean_diff']:+.4f} >= 0.01 -> "
          f"{'ADOPT the ranker' if adopt else 'KEEP the RRF order'}")
    else:
        adopt = compare_with_v1(ranker)

    shares = {f: float(np.mean([fold["importance"][f] for fold in results])) for f in features}
    say("\nfeature importance (LightGBM gain, share of the total, mean over folds, chosen model)\n| feature | share |\n|---|---|")
    for feature, share in sorted(shares.items(), key=lambda item: -item[1]):
        say(f"| {feature} | {share:.3f} |")

    say("\nablation: retrain without one feature group (each fold's chosen variant and settings)")
    say("| group removed | NDCG@10 | change vs full ranker | 95% CI of the paired change |\n|---|---|---|---|")
    for group, per_fold in ablation.items():
        scores = merge(per_fold)
        pr = paired_comparison(ranker, scores)
        say(f"| {group} | {fold_mean_std(scores, used)} | {pr['mean_diff']:+.4f} | [{pr['ci_low']:+.4f}, {pr['ci_high']:+.4f}] |")

    saved = {
        "label_gain": LABEL_GAIN, "version": args.version, "features": features, "feature_groups": groups, "quick": args.quick,
        "folds": [{"fold": r["fold"], "chosen": r["chosen"], "test_ids": r["test_ids"], "importance": r["importance"],
                   "variants": r["variants"]} for r in results],
        "scores": {name.strip("*"): {str(q): v for q, v in scores.items()} for name, scores in systems.items()},
        "ablation": {g: {str(q): v for q, v in merge(per_fold).items()} for g, per_fold in ablation.items()},
        "adopt": adopt,
    }
    (out_dir / "run.json").write_text(json.dumps(saved), encoding="utf-8")
    say(f"\nsaved: {out_dir / 'run.json'} and the fold models")
    (out_dir / "summary.md").write_text("\n".join(SUMMARY), encoding="utf-8")


if __name__ == "__main__":
    main()
