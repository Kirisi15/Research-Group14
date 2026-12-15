import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[2]

INPUT_FILE = (
    BASE_DIR
    / "data/output/modeling/model_results/validation_predictions/"
    / "A_all_features__Random_Forest__Original_predictions.csv"
)

OUTPUT_DIR = (
    BASE_DIR
    / "data/output/modeling/model_results/validation_analysis/plots"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(INPUT_FILE)

actual = df["actual_execution_time"]
predicted = df["predicted_execution_time"]

df["residual"] = predicted - actual
df["absolute_error"] = df["residual"].abs()

# --------------------------------------------------
# 1. Actual vs Predicted
# --------------------------------------------------

plt.figure(figsize=(9, 7))

plt.scatter(
    actual,
    predicted,
    alpha=0.35
)

max_value = max(actual.max(), predicted.max())

plt.plot(
    [0.001, max_value],
    [0.001, max_value],
    linestyle="--"
)

plt.xscale("log")
plt.yscale("log")

plt.xlabel("Actual Execution Time (ms)")
plt.ylabel("Predicted Execution Time (ms)")
plt.title("Actual vs Predicted Execution Time")

plt.tight_layout()
plt.savefig(
    OUTPUT_DIR / "actual_vs_predicted.png",
    dpi=300
)
plt.close()

# --------------------------------------------------
# 2. Residuals vs Actual
# --------------------------------------------------

plt.figure(figsize=(9, 7))

plt.scatter(
    actual,
    df["residual"],
    alpha=0.35
)

plt.axhline(
    y=0,
    linestyle="--"
)

plt.xscale("log")

plt.xlabel("Actual Execution Time (ms)")
plt.ylabel("Residual (Predicted - Actual) (ms)")
plt.title("Residuals vs Actual Execution Time")

plt.tight_layout()
plt.savefig(
    OUTPUT_DIR / "residuals_vs_actual.png",
    dpi=300
)
plt.close()

# --------------------------------------------------
# 3. Absolute Error Distribution
# --------------------------------------------------

plt.figure(figsize=(9, 7))

plt.hist(
    df["absolute_error"],
    bins=50
)

plt.xlabel("Absolute Prediction Error (ms)")
plt.ylabel("Frequency")
plt.title("Distribution of Absolute Prediction Errors")

plt.tight_layout()
plt.savefig(
    OUTPUT_DIR / "absolute_error_distribution.png",
    dpi=300
)
plt.close()

print("=" * 65)
print("VALIDATION ERROR VISUALISATION")
print("=" * 65)

print("Observations:", len(df))
print("Mean absolute error:", df["absolute_error"].mean())
print("Median absolute error:", df["absolute_error"].median())
print("Mean residual:", df["residual"].mean())

print("\nPlots saved to:", OUTPUT_DIR)