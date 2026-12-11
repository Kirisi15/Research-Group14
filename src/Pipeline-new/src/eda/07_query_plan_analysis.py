
from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt


# --------------------------------------------------
# PATHS
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parents[2]

INPUT_FILE = BASE_DIR / "data" / "output" / "final_dataset.csv"
OUTPUT_DIR = BASE_DIR / "data" / "output" / "eda" / "query_plan_analysis"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# --------------------------------------------------
# QUERY PLAN FEATURES
# --------------------------------------------------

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

REQUIRED_COLUMNS = PLAN_FEATURES + [
    "node_type",
    "execution_time",
]


# --------------------------------------------------
# LOAD DATA
# --------------------------------------------------

print("=" * 70)
print("V2 QUERY-PLAN ANALYSIS")
print("=" * 70)

df = pd.read_csv(INPUT_FILE)

print(f"\nDataset shape: {df.shape}")

missing_columns = [
    column for column in REQUIRED_COLUMNS
    if column not in df.columns
]

if missing_columns:
    raise ValueError(f"Missing columns: {missing_columns}")


# --------------------------------------------------
# 1. QUERY PLAN FEATURE STATISTICS
# --------------------------------------------------

print("\n1. QUERY PLAN FEATURE STATISTICS")
print("-" * 70)

plan_summary = df[PLAN_FEATURES].describe().T

plan_summary["median"] = df[PLAN_FEATURES].median()
plan_summary["skewness"] = df[PLAN_FEATURES].skew()
plan_summary["zero_count"] = (df[PLAN_FEATURES] == 0).sum()

plan_summary["zero_percentage"] = (
    plan_summary["zero_count"] / len(df) * 100
)

plan_summary.to_csv(
    OUTPUT_DIR / "query_plan_feature_statistics.csv"
)

print(
    plan_summary[
        [
            "mean",
            "median",
            "std",
            "min",
            "max",
            "skewness",
            "zero_percentage",
        ]
    ].round(3).to_string()
)


# --------------------------------------------------
# 2. NODE TYPE ANALYSIS
# --------------------------------------------------

print("\n2. NODE TYPE DISTRIBUTION AND EXECUTION TIME")
print("-" * 70)

node_summary = (
    df.groupby("node_type")
    .agg(
        observation_count=("node_type", "size"),
        mean_execution_time=("execution_time", "mean"),
        median_execution_time=("execution_time", "median"),
        mean_plan_rows=("plan_rows", "mean"),
        median_plan_rows=("plan_rows", "median"),
    )
    .sort_values("observation_count", ascending=False)
)

node_summary["percentage"] = (
    node_summary["observation_count"] / len(df) * 100
)

node_summary.to_csv(
    OUTPUT_DIR / "node_type_execution_summary.csv"
)

print(node_summary.round(3).to_string())


# --------------------------------------------------
# 3. PLAN FEATURE CORRELATION WITH EXECUTION TIME
# --------------------------------------------------

print("\n3. PLAN FEATURE CORRELATION WITH EXECUTION TIME")
print("-" * 70)

correlation = (
    df[PLAN_FEATURES + ["execution_time"]]
    .corr(method="spearman")["execution_time"]
    .drop("execution_time")
    .sort_values(key=abs, ascending=False)
)

correlation.to_csv(
    OUTPUT_DIR / "plan_feature_execution_correlations.csv",
    header=["spearman_correlation"],
)

print(correlation.round(4).to_string())


# --------------------------------------------------
# 4. EXECUTION TIME BY PLAN ROW GROUPS
# --------------------------------------------------

print("\n4. EXECUTION TIME BY ESTIMATED PLAN ROW GROUPS")
print("-" * 70)

df["plan_rows_group"] = pd.qcut(
    df["plan_rows"],
    q=5,
    duplicates="drop",
)

plan_rows_summary = (
    df.groupby("plan_rows_group", observed=True)
    .agg(
        observation_count=("execution_time", "size"),
        median_plan_rows=("plan_rows", "median"),
        median_execution_time=("execution_time", "median"),
        mean_execution_time=("execution_time", "mean"),
    )
)

plan_rows_summary.to_csv(
    OUTPUT_DIR / "execution_time_by_plan_rows_group.csv"
)

print(plan_rows_summary.round(3).to_string())


# --------------------------------------------------
# 5. QUERY PLAN FEATURE DISTRIBUTIONS
# --------------------------------------------------

print("\n5. GENERATING QUERY PLAN FEATURE DISTRIBUTIONS")

for feature in PLAN_FEATURES:

    plt.figure(figsize=(8, 5))

    plt.hist(df[feature].dropna(), bins=40)

    plt.title(f"{feature} Distribution")
    plt.xlabel(feature)
    plt.ylabel("Frequency")

    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR / f"{feature}_distribution.png",
        dpi=150,
    )

    plt.close()


# --------------------------------------------------
# 6. PLAN ROWS VS EXECUTION TIME
# --------------------------------------------------

plt.figure(figsize=(9, 6))

plt.scatter(
    df["plan_rows"],
    df["execution_time"],
    alpha=0.25,
    s=12,
)

plt.xscale("symlog")
plt.yscale("log")

plt.title("Estimated Plan Rows vs Execution Time")
plt.xlabel("Estimated Plan Rows (symlog scale)")
plt.ylabel("Execution Time (ms, log scale)")

plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "plan_rows_vs_execution_time.png",
    dpi=150,
)

plt.close()


# --------------------------------------------------
# 7. NODE TYPE FREQUENCY
# --------------------------------------------------

node_counts = df["node_type"].value_counts()

plt.figure(figsize=(10, 6))

node_counts.plot(kind="bar")

plt.title("Query Plan Node Type Frequency")
plt.xlabel("Node Type")
plt.ylabel("Observation Count")
plt.xticks(rotation=45, ha="right")

plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "query_plan_node_type_frequency.png",
    dpi=150,
)

plt.close()


# --------------------------------------------------
# 8. NODE TYPE MEDIAN EXECUTION TIME
# --------------------------------------------------

node_medians = (
    df.groupby("node_type")["execution_time"]
    .median()
    .sort_values(ascending=False)
)

plt.figure(figsize=(10, 6))

node_medians.plot(kind="bar")

plt.title("Median Execution Time by Node Type")
plt.xlabel("Node Type")
plt.ylabel("Median Execution Time (ms)")
plt.xticks(rotation=45, ha="right")

plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "median_execution_time_by_node_type.png",
    dpi=150,
)

plt.close()


# --------------------------------------------------
# OUTPUT
# --------------------------------------------------

print("\nOUTPUT DIRECTORY")
print("-" * 70)
print(OUTPUT_DIR)

print("\nQuery-plan analysis completed successfully.")
