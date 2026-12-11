
from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt


# --------------------------------------------------
# PATHS
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parents[2]

INPUT_FILE = BASE_DIR / "data" / "output" / "final_dataset.csv"
OUTPUT_DIR = BASE_DIR / "data" / "output" / "eda" / "feature_analysis"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# --------------------------------------------------
# FEATURE GROUPS
# --------------------------------------------------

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
]

SYSTEM_FEATURES = [
    "cpu_percent",
    "memory_used_mb",
    "disk_read_bytes",
    "disk_write_bytes",
]

FEATURE_GROUPS = {
    "semantic": SEMANTIC_FEATURES,
    "query_plan": PLAN_FEATURES,
    "system_metrics": SYSTEM_FEATURES,
}


# --------------------------------------------------
# LOAD DATA
# --------------------------------------------------

print("=" * 70)
print("V2 FEATURE ANALYSIS")
print("=" * 70)

df = pd.read_csv(INPUT_FILE)

print(f"\nDataset shape: {df.shape}")


# --------------------------------------------------
# VALIDATE FEATURES
# --------------------------------------------------

all_features = [
    feature
    for features in FEATURE_GROUPS.values()
    for feature in features
]

missing_features = [
    feature for feature in all_features
    if feature not in df.columns
]

if missing_features:
    raise ValueError(f"Missing expected features: {missing_features}")


# --------------------------------------------------
# DESCRIPTIVE STATISTICS
# --------------------------------------------------

print("\nCalculating descriptive statistics...")

statistics = df[all_features].describe().T

statistics["median"] = df[all_features].median()
statistics["skewness"] = df[all_features].skew()
statistics["zero_count"] = (df[all_features] == 0).sum()
statistics["zero_percentage"] = (
    statistics["zero_count"] / len(df) * 100
)
statistics["unique_values"] = df[all_features].nunique()

statistics.to_csv(OUTPUT_DIR / "feature_descriptive_statistics.csv")


# --------------------------------------------------
# FEATURE GROUP SUMMARY
# --------------------------------------------------

group_summary = []

for group_name, features in FEATURE_GROUPS.items():
    group_summary.append({
        "feature_group": group_name,
        "feature_count": len(features),
        "mean_skewness": df[features].skew().mean(),
        "features_with_zero_values": sum(
            (df[feature] == 0).any()
            for feature in features
        ),
    })

pd.DataFrame(group_summary).to_csv(
    OUTPUT_DIR / "feature_group_summary.csv",
    index=False
)


# --------------------------------------------------
# FEATURE DISTRIBUTION HISTOGRAMS
# --------------------------------------------------

print("\nGenerating feature distribution plots...")

for group_name, features in FEATURE_GROUPS.items():

    for feature in features:

        plt.figure(figsize=(8, 5))

        plt.hist(df[feature].dropna(), bins=40)

        plt.title(f"{feature} Distribution")
        plt.xlabel(feature)
        plt.ylabel("Frequency")

        plt.tight_layout()

        plt.savefig(
            OUTPUT_DIR / f"{group_name}_{feature}_histogram.png",
            dpi=150
        )

        plt.close()


# --------------------------------------------------
# NODE TYPE DISTRIBUTION
# --------------------------------------------------

print("\nAnalysing node_type distribution...")

node_type_summary = (
    df["node_type"]
    .value_counts(dropna=False)
    .rename_axis("node_type")
    .reset_index(name="count")
)

node_type_summary["percentage"] = (
    node_type_summary["count"] / len(df) * 100
)

node_type_summary.to_csv(
    OUTPUT_DIR / "node_type_distribution.csv",
    index=False
)

plt.figure(figsize=(10, 6))

node_type_summary.plot(
    x="node_type",
    y="count",
    kind="bar",
    legend=False,
    figsize=(10, 6)
)

plt.title("Query Plan Node Type Distribution")
plt.xlabel("Node Type")
plt.ylabel("Frequency")
plt.xticks(rotation=45, ha="right")
plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "node_type_distribution.png",
    dpi=150
)

plt.close()


# --------------------------------------------------
# PRINT RESULTS
# --------------------------------------------------

print("\nFEATURE GROUP SUMMARY")
print("-" * 70)

print(pd.DataFrame(group_summary).to_string(index=False))

print("\nFEATURES WITH HIGHEST SKEWNESS")
print("-" * 70)

print(
    statistics[["skewness", "zero_percentage", "unique_values"]]
    .sort_values("skewness", key=abs, ascending=False)
    .head(10)
    .to_string()
)

print("\nNODE TYPE DISTRIBUTION")
print("-" * 70)

print(node_type_summary.to_string(index=False))

print("\nOUTPUT DIRECTORY")
print("-" * 70)
print(OUTPUT_DIR)

print("\nFeature analysis completed successfully.")
