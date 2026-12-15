
# ============================================================
# V2 - VALIDATION ERROR ANALYSIS BY QUERY COMPLEXITY
# ============================================================

import pandas as pd
import numpy as np

from pathlib import Path
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

# ------------------------------------------------------------
# 1. Paths
# ------------------------------------------------------------

BASE_DIR = Path(__file__).resolve().parents[2]

COMPLEXITY_FILE = (
    BASE_DIR / "data/output/eda/query_complexity.csv"
)

PREDICTIONS_FILE = (
    BASE_DIR
    / "data/output/modeling/model_results/"
    / "validation_predictions/"
    / "A_all_features__Random_Forest__Original_predictions.csv"
)

OUTPUT_DIR = (
    BASE_DIR / "data/output/modeling/model_results/"
    / "validation_analysis"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# ------------------------------------------------------------
# 2. Load data
# ------------------------------------------------------------

complexity_df = pd.read_csv(COMPLEXITY_FILE)

predictions_df = pd.read_csv(PREDICTIONS_FILE)

print("=" * 65)
print("VALIDATION ERROR ANALYSIS BY QUERY COMPLEXITY")
print("=" * 65)

print("Complexity records:", len(complexity_df))
print("Validation observations:", len(predictions_df))

# ------------------------------------------------------------
# 3. Validate query identifiers
# ------------------------------------------------------------

if complexity_df["query_id"].duplicated().any():
    raise ValueError(
        "Duplicate query_id values found in complexity dataset."
    )

if predictions_df["query_id"].isna().any():
    raise ValueError("Missing query_id in predictions.")

# ------------------------------------------------------------
# 4. Join complexity labels with predictions
# ------------------------------------------------------------

complexity_labels = complexity_df[
    ["query_id", "complexity"]
]

merged_df = predictions_df.merge(
    complexity_labels,
    on="query_id",
    how="left",
    validate="many_to_one",
    indicator=True
)

unmatched = (merged_df["_merge"] != "both").sum()

if unmatched > 0:
    raise ValueError(
        f"{unmatched} validation observations have no complexity label."
    )

merged_df.drop(columns=["_merge"], inplace=True)

print("\nMerge validation successful.")
print("Matched observations:", len(merged_df))
print("Unmatched observations:", unmatched)

# ------------------------------------------------------------
# 5. Calculate prediction errors
# ------------------------------------------------------------

merged_df["absolute_error"] = (
    merged_df["actual_execution_time"]
    - merged_df["predicted_execution_time"]
).abs()

merged_df["squared_error"] = (
    merged_df["actual_execution_time"]
    - merged_df["predicted_execution_time"]
) ** 2

# ------------------------------------------------------------
# 6. Calculate metrics by complexity
# ------------------------------------------------------------

results = []

complexity_order = [
    "Simple",
    "Intermediate",
    "Complex"
]

for category in complexity_order:

    group = merged_df[
        merged_df["complexity"] == category
    ]

    if group.empty:
        continue

    actual = group["actual_execution_time"]
    predicted = group["predicted_execution_time"]

    mae = mean_absolute_error(actual, predicted)

    rmse = np.sqrt(
        mean_squared_error(actual, predicted)
    )

    r2 = r2_score(actual, predicted)

    results.append({
        "Complexity": category,
        "Observations": len(group),
        "Unique_Queries": group["query_id"].nunique(),
        "Mean_Actual_ms": actual.mean(),
        "Median_Actual_ms": actual.median(),
        "Mean_Predicted_ms": predicted.mean(),
        "Median_Predicted_ms": predicted.median(),
        "MAE_ms": mae,
        "RMSE_ms": rmse,
        "R2": r2
    })

results_df = pd.DataFrame(results)

# ------------------------------------------------------------
# 7. Display results
# ------------------------------------------------------------

print("\nCOMPLEXITY-BASED VALIDATION RESULTS")
print("=" * 65)

print(
    results_df.to_string(
        index=False,
        float_format=lambda x: f"{x:,.4f}"
    )
)

# ------------------------------------------------------------
# 8. Save results
# ------------------------------------------------------------

metrics_path = OUTPUT_DIR / "complexity_validation_metrics.csv"

observations_path = (
    OUTPUT_DIR / "validation_predictions_with_complexity.csv"
)

results_df.to_csv(metrics_path, index=False)

merged_df.to_csv(observations_path, index=False)

print("\nAnalysis completed successfully.")

print("\nSaved files:")
print(metrics_path)
print(observations_path)

print("\nTotal observations analysed:", len(merged_df))
