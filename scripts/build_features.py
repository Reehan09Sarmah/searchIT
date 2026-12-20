from tqdm import tqdm

from searchit.features import FEATURES_PATH, build_features_table, save_features


def main():
    table = build_features_table(progress=lambda items: tqdm(items, desc="queries"))
    save_features(table)
    print(f"saved {len(table):,} rows x {table.shape[1]} columns to {FEATURES_PATH}")


if __name__ == "__main__":
    main()
