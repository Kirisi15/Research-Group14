
from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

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
print("V2 EXECUTION TIME ANALYSIS")
print("=" * 70)

df = pd.read_csv(DATASET_FILE)

if "execution_time" not in df.columns:
    raise ValueError("execution_time column not found.")

execution_time = pd.to_numeric(
    df["execution_time"], errors="coerce"
).dropna()

if (execution_time <= 0).any():
    raise ValueError("Non-positive execution times found.")

print(f"\nTotal observations: {len(execution_time):,}")

# ============================================================
# DESCRIPTIVE STATISTICS
# ============================================================

print("\nDESCRIPTIVE STATISTICS")
print("-" * 70)

statistics = {
    "count": execution_time.count(),
    "mean": execution_time.mean(),
    "median": execution_time.median(),
    "standard_deviation": execution_time.std(),
    "minimum": execution_time.min(),
    "maximum": execution_time.max(),
    "25th_percentile": execution_time.quantile(0.25),
    "75th_percentile": execution_time.quantile(0.75),
    "90th_percentile": execution_time.quantile(0.90),
    "95th_percentile": execution_time.quantile(0.95),
    "99th_percentile": execution_time.quantile(0.99),
    "skewness": execution_time.skew(),
}

for name, value in statistics.items():
    print(f"{name:<25}: {value:,.4f}")

# ============================================================
# OUTLIER ANALYSIS — IQR METHOD
# ============================================================

print("\nOUTLIER ANALYSIS (IQR METHOD)")
print("-" * 70)

q1 = execution_time.quantile(0.25)
q3 = execution_time.quantile(0.75)
iqr = q3 - q1

lower_bound = q1 - 1.5 * iqr
upper_bound = q3 + 1.5 * iqr

outliers = execution_time[
    (execution_time < lower_bound) |
    (execution_time > upper_bound)
]

outlier_percentage = len(outliers) / len(execution_time) * 100

print(f"Q1:                  {q1:,.4f} ms")
print(f"Q3:                  {q3:,.4f} ms")
print(f"IQR:                 {iqr:,.4f} ms")
print(f"Lower bound:         {lower_bound:,.4f} ms")
print(f"Upper bound:         {upper_bound:,.4f} ms")
print(f"Outlier count:       {len(outliers):,}")
print(f"Outlier percentage:  {outlier_percentage:.2f}%")

# ============================================================
# HISTOGRAM — ORIGINAL SCALE
# ============================================================

plt.figure(figsize=(10, 6))
plt.hist(execution_time, bins=60, edgecolor="black")
plt.title("V2 Execution Time Distribution (Original Scale)")
plt.xlabel("Execution Time (ms)")
plt.ylabel("Frequency")
plt.tight_layout()
plt.savefig(OUTPUT_DIR / "execution_time_histogram.png", dpi=300)
plt.close()

# ============================================================
# HISTOGRAM — LOG1P SCALE
# ============================================================

log_execution_time = np.log1p(execution_time)

plt.figure(figsize=(10, 6))
plt.hist(log_execution_time, bins=60, edgecolor="black")
plt.title("V2 Execution Time Distribution (Log1p Scale)")
plt.xlabel("Log1p(Execution Time)")
plt.ylabel("Frequency")
plt.tight_layout()
plt.savefig(OUTPUT_DIR / "execution_time_log_histogram.png", dpi=300)
plt.close()

# ============================================================
# BOXPLOT — ORIGINAL SCALE
# ============================================================

plt.figure(figsize=(9, 5))
plt.boxplot(execution_time, vert=False, showfliers=True)
plt.title("V2 Execution Time Boxplot")
plt.xlabel("Execution Time (ms)")
plt.tight_layout()
plt.savefig(OUTPUT_DIR / "execution_time_boxplot.png", dpi=300)
plt.close()

# ============================================================
# BOXPLOT — LOG1P SCALE
# ============================================================

plt.figure(figsize=(9, 5))
plt.boxplot(log_execution_time, vert=False, showfliers=True)
plt.title("V2 Execution Time Boxplot (Log1p Scale)")
plt.xlabel("Log1p(Execution Time)")
plt.tight_layout()
plt.savefig(OUTPUT_DIR / "execution_time_log_boxplot.png", dpi=300)
plt.close()

# ============================================================
# SAVE STATISTICS
# ============================================================

statistics_df = pd.DataFrame(
    list(statistics.items()),
    columns=["metric", "value"]
)

statistics_df.to_csv(
    OUTPUT_DIR / "execution_time_statistics.csv",
    index=False
)

outlier_summary = pd.DataFrame([{
    "q1": q1,
    "q3": q3,
    "iqr": iqr,
    "lower_bound": lower_bound,
    "upper_bound": upper_bound,
    "outlier_count": len(outliers),
    "outlier_percentage": outlier_percentage,
}])

outlier_summary.to_csv(
    OUTPUT_DIR / "execution_time_outlier_summary.csv",
    index=False
)

# ============================================================
# FINISH
# ============================================================

print("\nOUTPUT FILES")
print("-" * 70)

for filename in [
    "execution_time_statistics.csv",
    "execution_time_outlier_summary.csv",
    "execution_time_histogram.png",
    "execution_time_log_histogram.png",
    "execution_time_boxplot.png",
    "execution_time_log_boxplot.png",
]:
    print(OUTPUT_DIR / filename)

print("\nExecution-time analysis completed successfully.")
