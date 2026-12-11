
from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns


# --------------------------------------------------
# PATHS
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parents[2]

INPUT_FILE = BASE_DIR / "data" / "output" / "final_dataset.csv"
OUTPUT_DIR = BASE_DIR / "data" / "output" / "eda" / "feature_relationships"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# --------------------------------------------------
# FEATURE DEFINITIONS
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

FEATURES = SEMANTIC_FEATURES + PLAN_FEATURES + SYSTEM_FEATURES


# --------------------------------------------------
# LOAD DATA
# --------------------------------------------------

print("=" * 70)
print("V2 FEATURE RELATIONSHIP ANALYSIS")
print("=" * 70)

df = pd.read_csv(INPUT_FILE)

print(f"\nDataset shape: {df.shape}")
print(f"Number of numerical predictor features: {len(FEATURES)}")


# --------------------------------------------------
# VALIDATE FEATURES
# --------------------------------------------------

missing_features = [
    feature for feature in FEATURES
    if feature not in df.columns
]

if missing_features:
    raise ValueError(f"Missing features: {missing_features}")

feature_df = df[FEATURES].copy()

# Remove constant features if any exist.
constant_features = [
    column for column in feature_df.columns
    if feature_df[column].nunique() <= 1
]

if constant_features:
    print("\nConstant features excluded:", constant_features)
    feature_df = feature_df.drop(columns=constant_features)
else:
    print("\nNo constant numerical features found.")


# --------------------------------------------------
# 1. PEARSON CORRELATION
# --------------------------------------------------

print("\n1. CALCULATING PEARSON CORRELATION")

pearson_corr = feature_df.corr(method="pearson")

pearson_corr.to_csv(
    OUTPUT_DIR / "pearson_feature_correlations.csv"
)

plt.figure(figsize=(18, 14))

sns.heatmap(
    pearson_corr,
    cmap="coolwarm",
    center=0,
    annot=True,
    fmt=".2f",
    square=True,
    linewidths=0.3,
)

plt.title("Pearson Correlation Between Predictor Features")
plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "pearson_feature_heatmap.png",
    dpi=200,
)

plt.close()


# --------------------------------------------------
# 2. SPEARMAN CORRELATION
# --------------------------------------------------

print("2. CALCULATING SPEARMAN CORRELATION")

spearman_corr = feature_df.corr(method="spearman")

spearman_corr.to_csv(
    OUTPUT_DIR / "spearman_feature_correlations.csv"
)

plt.figure(figsize=(18, 14))

sns.heatmap(
    spearman_corr,
    cmap="coolwarm",
    center=0,
    annot=True,
    fmt=".2f",
    square=True,
    linewidths=0.3,
)

plt.title("Spearman Correlation Between Predictor Features")
plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "spearman_feature_heatmap.png",
    dpi=200,
)

plt.close()


# --------------------------------------------------
# 3. HIGHLY CORRELATED FEATURE PAIRS
# --------------------------------------------------

print("\n3. IDENTIFYING HIGHLY CORRELATED FEATURE PAIRS")

threshold = 0.80

upper_triangle = pearson_corr.where(
    pd.DataFrame(
        True,
        index=pearson_corr.index,
        columns=pearson_corr.columns,
    ).where(
        ~pd.DataFrame(
            [[False] * len(pearson_corr.columns)] * len(pearson_corr),
            index=pearson_corr.index,
            columns=pearson_corr.columns,
        )
    )
)

# Use the upper triangle to avoid duplicate pairs.
upper_triangle = pearson_corr.where(
    pd.DataFrame(
        [
            [column_index > row_index
             for column_index in range(len(pearson_corr.columns))]
            for row_index in range(len(pearson_corr.index))
        ],
        index=pearson_corr.index,
        columns=pearson_corr.columns,
    )
)

high_pairs = upper_triangle.stack().reset_index()

high_pairs.columns = [
    "feature_1",
    "feature_2",
    "pearson_correlation",
]

high_pairs["absolute_correlation"] = (
    high_pairs["pearson_correlation"].abs()
)

high_pairs = high_pairs[
    high_pairs["absolute_correlation"] >= threshold
].sort_values(
    "absolute_correlation",
    ascending=False,
)

high_pairs.to_csv(
    OUTPUT_DIR / "highly_correlated_feature_pairs.csv",
    index=False,
)

print(f"\nThreshold: |r| >= {threshold}")
print(f"Number of highly correlated pairs: {len(high_pairs)}")

if high_pairs.empty:
    print("No highly correlated feature pairs found.")
else:
    print(high_pairs.round(4).to_string(index=False))


# --------------------------------------------------
# 4. FEATURE GROUP CORRELATIONS
# --------------------------------------------------

print("\n4. FEATURE GROUP CORRELATION ANALYSIS")

feature_groups = {
    "semantic": SEMANTIC_FEATURES,
    "query_plan": PLAN_FEATURES,
    "system_metrics": SYSTEM_FEATURES,
}

group_results = []

for group_1, features_1 in feature_groups.items():

    for group_2, features_2 in feature_groups.items():

        if group_1 > group_2:
            continue

        available_1 = [
            feature for feature in features_1
            if feature in feature_df.columns
        ]

        available_2 = [
            feature for feature in features_2
            if feature in feature_df.columns
        ]

        if group_1 == group_2:
            continue

        values = [
            abs(pearson_corr.loc[f1, f2])
            for f1 in available_1
            for f2 in available_2
        ]

        if values:
            group_results.append({
                "feature_group_1": group_1,
                "feature_group_2": group_2,
                "mean_absolute_correlation": sum(values) / len(values),
                "maximum_absolute_correlation": max(values),
                "feature_pair_count": len(values),
            })

group_summary = pd.DataFrame(group_results)

group_summary.to_csv(
    OUTPUT_DIR / "feature_group_correlation_summary.csv",
    index=False,
)

print(group_summary.round(4).to_string(index=False))


# --------------------------------------------------
# 5. VARIANCE INFLATION FACTOR
# --------------------------------------------------

print("\n5. VARIANCE INFLATION FACTOR ANALYSIS")

from statsmodels.stats.outliers_influence import variance_inflation_factor

# Standardise features for numerical stability.
# VIF is calculated on predictor features only.
vif_data = feature_df.copy()

# Drop rows with missing or infinite values.
vif_data = vif_data.replace([float("inf"), float("-inf")], pd.NA)
vif_data = vif_data.dropna()

# Remove any remaining constant columns.
vif_data = vif_data.loc[:, vif_data.nunique() > 1]

vif_results = []

if len(vif_data) > 0 and vif_data.shape[1] > 1:

    for index, feature in enumerate(vif_data.columns):

        vif = variance_inflation_factor(
            vif_data.values,
            index,
        )

        vif_results.append({
            "feature": feature,
            "VIF": vif,
        })

    vif_df = pd.DataFrame(vif_results).sort_values(
        "VIF",
        ascending=False,
    )

    vif_df.to_csv(
        OUTPUT_DIR / "variance_inflation_factors.csv",
        index=False,
    )

    print(vif_df.round(3).to_string(index=False))

else:
    print("Insufficient valid data for VIF calculation.")


# --------------------------------------------------
# OUTPUT
# --------------------------------------------------

print("\nOUTPUT DIRECTORY")
print("-" * 70)
print(OUTPUT_DIR)

print("\nFeature relationship analysis completed successfully.")
