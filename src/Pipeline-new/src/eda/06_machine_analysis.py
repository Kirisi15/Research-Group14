
from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt


# --------------------------------------------------
# PATHS
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parents[2]

INPUT_FILE = BASE_DIR / "data" / "output" / "final_dataset.csv"
OUTPUT_DIR = BASE_DIR / "data" / "output" / "eda" / "machine_analysis"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# --------------------------------------------------
# LOAD DATA
# --------------------------------------------------

print("=" * 70)
print("V2 MACHINE ANALYSIS")
print("=" * 70)

df = pd.read_csv(INPUT_FILE)

print(f"\nDataset shape: {df.shape}")
print(f"Number of machines: {df['machine_name'].nunique()}")


# --------------------------------------------------
# MACHINE DISTRIBUTION
# --------------------------------------------------

machine_counts = (
    df["machine_name"]
    .value_counts()
    .rename_axis("machine_name")
    .reset_index(name="observation_count")
)

machine_counts["percentage"] = (
    machine_counts["observation_count"] / len(df) * 100
)

machine_counts.to_csv(
    OUTPUT_DIR / "machine_observation_distribution.csv",
    index=False
)

print("\nOBSERVATIONS PER MACHINE")
print("-" * 70)
print(machine_counts.to_string(index=False))


# --------------------------------------------------
# EXECUTION TIME STATISTICS
# --------------------------------------------------

execution_summary = (
    df.groupby("machine_name")["execution_time"]
    .agg(
        observation_count="count",
        mean="mean",
        median="median",
        std="std",
        minimum="min",
        maximum="max",
    )
)

execution_summary["p95"] = (
    df.groupby("machine_name")["execution_time"]
    .quantile(0.95)
)

execution_summary["p99"] = (
    df.groupby("machine_name")["execution_time"]
    .quantile(0.99)
)

execution_summary.to_csv(
    OUTPUT_DIR / "machine_execution_time_statistics.csv"
)

print("\nEXECUTION TIME STATISTICS BY MACHINE")
print("-" * 70)
print(execution_summary.round(3).to_string())


# --------------------------------------------------
# SYSTEM METRICS BY MACHINE
# --------------------------------------------------

system_metrics = [
    "cpu_percent",
    "memory_used_mb",
    "disk_read_bytes",
    "disk_write_bytes",
]

system_summary = (
    df.groupby("machine_name")[system_metrics]
    .agg(["mean", "median", "std", "min", "max"])
)

system_summary.to_csv(
    OUTPUT_DIR / "machine_system_metrics_statistics.csv"
)

print("\nSYSTEM METRICS BY MACHINE")
print("-" * 70)
print(system_summary.round(3).to_string())


# --------------------------------------------------
# EXECUTION TIME BOXPLOT
# --------------------------------------------------

plt.figure(figsize=(12, 6))

machine_order = machine_counts["machine_name"].tolist()

boxplot_data = [
    df.loc[
        df["machine_name"] == machine,
        "execution_time"
    ].dropna()
    for machine in machine_order
]

plt.boxplot(
    boxplot_data,
    tick_labels=machine_order,
    showfliers=False
)

plt.yscale("log")
plt.title("Execution Time Distribution by Machine (Log Scale)")
plt.xlabel("Machine")
plt.ylabel("Execution Time (ms, log scale)")
plt.xticks(rotation=30, ha="right")
plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "execution_time_by_machine_boxplot.png",
    dpi=150
)

plt.close()


# --------------------------------------------------
# MEDIAN EXECUTION TIME COMPARISON
# --------------------------------------------------

median_times = (
    df.groupby("machine_name")["execution_time"]
    .median()
    .sort_values(ascending=False)
)

plt.figure(figsize=(10, 6))

median_times.plot(kind="bar")

plt.title("Median Execution Time by Machine")
plt.xlabel("Machine")
plt.ylabel("Median Execution Time (ms)")
plt.xticks(rotation=30, ha="right")
plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "median_execution_time_by_machine.png",
    dpi=150
)

plt.close()


# --------------------------------------------------
# MACHINE AND QUERY COVERAGE
# --------------------------------------------------

query_coverage = (
    df.groupby("query_id")["machine_name"]
    .nunique()
    .value_counts()
    .sort_index()
    .rename_axis("number_of_machines")
    .reset_index(name="query_count")
)

query_coverage.to_csv(
    OUTPUT_DIR / "query_machine_coverage.csv",
    index=False
)

print("\nQUERY COVERAGE ACROSS MACHINES")
print("-" * 70)
print(query_coverage.to_string(index=False))


# --------------------------------------------------
# OUTPUT
# --------------------------------------------------

print("\nOUTPUT DIRECTORY")
print("-" * 70)
print(OUTPUT_DIR)

print("\nMachine analysis completed successfully.")
