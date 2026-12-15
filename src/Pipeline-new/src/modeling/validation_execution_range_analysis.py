
import pandas as pd
import numpy as np

from pathlib import Path
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

BASE_DIR = Path(__file__).resolve().parents[2]

INPUT_FILE = (
    BASE_DIR
    / "data/output/modeling/model_results/validation_analysis/"
    / "validation_predictions_with_complexity.csv"
)

OUTPUT_DIR = (
    BASE_DIR
    / "data/output/modeling/model_results/validation_analysis"
)

df = pd.read_csv(INPUT_FILE)

# Calculate prediction errors
df["error_ms"] = (
    df["predicted_execution_time"]
    - df["actual_execution_time"]
)

df["absolute_error_ms"] = df["error_ms"].abs()

# Divide observations into five actual execution-time ranges
df["execution_range"] = pd.qcut(
    df["actual_execution_time"],
    q=5,
    duplicates="drop"
)

results = []

for execution_range, group in df.groupby(
    "execution_range",
    observed=True
):

    actual = group["actual_execution_time"]
    predicted = group["predicted_execution_time"]

    results.append({
        "Execution_Time_Range_ms": str(execution_range),
        "Observations": len(group),
        "Mean_Actual_ms": actual.mean(),
        "Mean_Predicted_ms": predicted.mean(),
        "MAE_ms": mean_absolute_error(actual, predicted),
        "RMSE_ms": np.sqrt(mean_squared_error(actual, predicted)),
        "R2": r2_score(actual, predicted),
        "Mean_Error_ms": group["error_ms"].mean()
    })

results_df = pd.DataFrame(results)

print("=" * 75)
print("VALIDATION ERROR ANALYSIS BY EXECUTION-TIME RANGE")
print("=" * 75)

print(
    results_df.to_string(
        index=False,
        float_format=lambda x: f"{x:,.4f}"
    )
)

output_file = (
    OUTPUT_DIR / "execution_range_validation_metrics.csv"
)

results_df.to_csv(output_file, index=False)

print("\nResults saved to:", output_file)
