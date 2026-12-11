
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

# ============================================================
# PATHS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATASET_FILE = PROJECT_ROOT / "data" / "output" / "final_dataset.csv"
OUTPUT_DIR = PROJECT_ROOT / "data" / "output" / "eda"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# ============================================================
# LOAD DATA
# ============================================================

print("=" * 70)
print("V2 CORRELATION ANALYSIS")
print("=" * 70)

df = pd.read_csv(DATASET_FILE)

print(f"\nDataset shape: {df.shape}")

# ============================================================
# SELECT NUMERICAL FEATURES
# ============================================================

# Metadata and constant features are excluded.
excluded_columns = [
    "machine_name",
    "collected_by",
    "timestamp",
    "query_id",
    "template_id",
    "run_number",
    "node_type",
    "parallel_aware",
]

numeric_df = df.drop(
    columns=excluded_columns,
    errors="ignore"
).select_dtypes(include=[np.number])

# Remove columns with no variation.
constant_columns = [
    column for column in numeric_df.columns
    if numeric_df[column].nunique(dropna=True) <= 1
]

numeric_df = numeric_df.drop(columns=constant_columns)

if "execution_time" not in numeric_df.columns:
    raise ValueError("execution_time is missing from numerical data.")

print(f"Numerical columns analysed: {len(numeric_df.columns)}")
print("Constant columns excluded:", constant_columns)

# ============================================================
# PEARSON CORRELATION
# ============================================================

print("\nCalculating Pearson correlations...")

pearson_corr = numeric_df.corr(method="pearson")

pearson_corr.to_csv(
    OUTPUT_DIR / "pearson_correlation_matrix.csv"
)

# ============================================================
# SPEARMAN CORRELATION
# ============================================================

print("Calculating Spearman correlations...")

spearman_corr = numeric_df.corr(method="spearman")

spearman_corr.to_csv(
    OUTPUT_DIR / "spearman_correlation_matrix.csv"
)

# ============================================================
# CORRELATION WITH EXECUTION TIME
# ============================================================

pearson_target = (
    pearson_corr["execution_time"]
    .drop("execution_time")
    .sort_values(key=abs, ascending=False)
)

spearman_target = (
    spearman_corr["execution_time"]
    .drop("execution_time")
    .sort_values(key=abs, ascending=False)
)

target_corr = pd.DataFrame({
    "feature": pearson_target.index,
    "pearson_correlation": pearson_target.values,
    "spearman_correlation": spearman_target.reindex(
        pearson_target.index
    ).values,
})

target_corr["absolute_pearson"] = (
    target_corr["pearson_correlation"].abs()
)

target_corr["absolute_spearman"] = (
    target_corr["spearman_correlation"].abs()
)

target_corr.to_csv(
    OUTPUT_DIR / "execution_time_correlations.csv",
    index=False
)

print("\nPEARSON CORRELATION WITH EXECUTION TIME")
print("-" * 70)
print(pearson_target.to_string(float_format=lambda x: f"{x:.4f}"))

print("\nSPEARMAN CORRELATION WITH EXECUTION TIME")
print("-" * 70)
print(spearman_target.to_string(float_format=lambda x: f"{x:.4f}"))

# ============================================================
# PEARSON HEATMAP
# ============================================================

def save_heatmap(correlation, title, filename):
    fig, ax = plt.subplots(figsize=(16, 13))

    image = ax.imshow(
        correlation,
        cmap="coolwarm",
        vmin=-1,
        vmax=1,
        aspect="auto"
    )

    ax.set_xticks(range(len(correlation.columns)))
    ax.set_yticks(range(len(correlation.index)))

    ax.set_xticklabels(
        correlation.columns,
        rotation=90,
        fontsize=8
    )
    ax.set_yticklabels(
        correlation.index,
        fontsize=8
    )

    ax.set_title(title, fontsize=14, pad=15)

    colorbar = fig.colorbar(image, ax=ax)
    colorbar.set_label("Correlation coefficient")

    plt.tight_layout()
    plt.savefig(
        OUTPUT_DIR / filename,
        dpi=300,
        bbox_inches="tight"
    )
    plt.close()


save_heatmap(
    pearson_corr,
    "Pearson Correlation Matrix - V2 Dataset",
    "pearson_correlation_heatmap.png"
)

# ============================================================
# SPEARMAN HEATMAP
# ============================================================

save_heatmap(
    spearman_corr,
    "Spearman Correlation Matrix - V2 Dataset",
    "spearman_correlation_heatmap.png"
)

# ============================================================
# EXECUTION TIME CORRELATION BAR CHART
# ============================================================

plot_data = target_corr.sort_values(
    "spearman_correlation"
)

plt.figure(figsize=(11, 9))

plt.barh(
    plot_data["feature"],
    plot_data["spearman_correlation"]
)

plt.axvline(0, linewidth=0.8)
plt.xlabel("Spearman Correlation")
plt.ylabel("Feature")
plt.title("Feature Correlation with Execution Time - V2")
plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "execution_time_spearman_correlations.png",
    dpi=300
)
plt.close()

# ============================================================
# HIGHLY CORRELATED FEATURE PAIRS
# ============================================================

upper_triangle = pearson_corr.where(
    np.triu(
        np.ones(pearson_corr.shape),
        k=1
    ).astype(bool)
)

high_correlations = (
    upper_triangle
    .stack()
    .reset_index()
)

high_correlations.columns = [
    "feature_1",
    "feature_2",
    "pearson_correlation"
]

high_correlations["absolute_correlation"] = (
    high_correlations["pearson_correlation"].abs()
)

high_correlations = high_correlations[
    high_correlations["absolute_correlation"] >= 0.80
].sort_values(
    "absolute_correlation",
    ascending=False
)

high_correlations.to_csv(
    OUTPUT_DIR / "highly_correlated_feature_pairs.csv",
    index=False
)

print("\nHIGHLY CORRELATED FEATURE PAIRS (|r| >= 0.80)")
print("-" * 70)

if high_correlations.empty:
    print("No feature pairs met the threshold.")
else:
    print(high_correlations.to_string(index=False))

# ============================================================
# SAVE COMPLETION SUMMARY
# ============================================================

print("\nOUTPUT FILES")
print("-" * 70)

for filename in [
    "pearson_correlation_matrix.csv",
    "spearman_correlation_matrix.csv",
    "execution_time_correlations.csv",
    "pearson_correlation_heatmap.png",
    "spearman_correlation_heatmap.png",
    "execution_time_spearman_correlations.png",
    "highly_correlated_feature_pairs.csv",
]:
    print(OUTPUT_DIR / filename)

print("\nCorrelation analysis completed successfully.")
