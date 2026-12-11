from pathlib import Path
import pandas as pd

# Project paths
PROJECT_ROOT = Path(__file__).resolve().parents[2]

INPUT_FILE = PROJECT_ROOT / "data" / "output" / "final_dataset.csv"
OUTPUT_DIR = PROJECT_ROOT / "data" / "output" / "modeling"

# Feature groups
SEMANTIC_FEATURES = [
    "join_count",
    "where_count",
    "group_by_count",
    "order_by_count",
    "subquery_count",
    "query_length",
    "aggregate_count",
    "distinct_count",
    "condition_count",
    "table_count",
]

PLAN_FEATURES = [
    "seq_scan_count",
    "index_scan_count",
    "hash_join_count",
    "nested_loop_count",
    "merge_join_count",
    "sort_count",
    "aggregate_node_count",
    "total_nodes",
    "plan_rows",
    "node_type",
]

SYSTEM_FEATURES_ALL = [
    "cpu_percent",
    "memory_used_mb",
    "disk_read_bytes",
    "disk_write_bytes",
]

SYSTEM_FEATURES_NO_DISK = [
    "cpu_percent",
    "memory_used_mb",
]

TARGET = "execution_time"

GROUP_COLUMN = "query_id"


def main():
    print("Loading V2 dataset...")

    df = pd.read_csv(INPUT_FILE)

    print(f"Original dataset: {df.shape[0]} rows, {df.shape[1]} columns")

    # Check required columns
    required_columns = (
        SEMANTIC_FEATURES
        + PLAN_FEATURES
        + SYSTEM_FEATURES_ALL
        + [TARGET, GROUP_COLUMN]
    )

    missing_columns = [
        column for column in required_columns
        if column not in df.columns
    ]

    if missing_columns:
        raise ValueError(f"Missing required columns: {missing_columns}")

    # Check target validity
    if df[TARGET].isna().any() or (df[TARGET] <= 0).any():
        raise ValueError("Invalid execution_time values detected.")

    # Remove constant parallel_aware from modelling.
    # It remains unchanged in the original dataset.
    feature_groups = {
        "A_all_features": (
            SEMANTIC_FEATURES
            + PLAN_FEATURES
            + SYSTEM_FEATURES_ALL
        ),
        "B_without_disk_counters": (
            SEMANTIC_FEATURES
            + PLAN_FEATURES
            + SYSTEM_FEATURES_NO_DISK
        ),
    }

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    for name, features in feature_groups.items():
        output = df[features + [TARGET, GROUP_COLUMN]].copy()

        output_file = OUTPUT_DIR / f"{name}.csv"
        output.to_csv(output_file, index=False)

        print(f"\n{name}")
        print(f"Features: {len(features)}")
        print(f"Rows: {len(output)}")
        print(f"Saved: {output_file}")

    print("\nDataset preparation completed.")


if __name__ == "__main__":
    main()