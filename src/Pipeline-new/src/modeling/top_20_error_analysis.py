
import pandas as pd
import numpy as np
from pathlib import Path

# --------------------------------------------------
# 1. PATHS
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parents[2]

PREDICTION_FILE = (
    BASE_DIR
    / "data/output/modeling/model_results/validation_predictions/"
    / "A_all_features__Random_Forest__Original_predictions.csv"
)

VALIDATION_FILE = (
    BASE_DIR
    / "data/output/modeling/A_all_features/validation.csv"
)

COMPLEXITY_FILE = (
    BASE_DIR
    / "data/output/eda/query_complexity.csv"
)

QUERY_FILE = BASE_DIR / "data/input/queries.csv"

OUTPUT_DIR = (
    BASE_DIR
    / "data/output/modeling/model_results/validation_analysis"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# --------------------------------------------------
# 2. LOAD DATA
# --------------------------------------------------

predictions = pd.read_csv(PREDICTION_FILE)
validation = pd.read_csv(VALIDATION_FILE)
complexity = pd.read_csv(COMPLEXITY_FILE)

print("=" * 75)
print("TOP 20 VALIDATION PREDICTION ERROR ANALYSIS")
print("=" * 75)

print("\nPrediction observations:", len(predictions))
print("Validation observations:", len(validation))

# --------------------------------------------------
# 3. MATCH PREDICTIONS WITH VALIDATION FEATURES
# --------------------------------------------------

if len(predictions) != len(validation):
    raise ValueError(
        "Prediction and validation datasets have different row counts."
    )

# Verify that predictions correspond to validation rows
if not np.allclose(
    predictions["actual_execution_time"].to_numpy(),
    validation["execution_time"].to_numpy(),
    rtol=1e-9,
    atol=1e-9
):
    raise ValueError(
        "Execution times do not match. "
        "Cannot safely align predictions by row order."
    )

# Align using original row order
validation = validation.reset_index(drop=True)
predictions = predictions.reset_index(drop=True)

df = pd.concat(
    [
        predictions,
        validation.drop(
            columns=["execution_time", "query_id"]
        )
    ],
    axis=1
)

print("\nPrediction and validation features matched successfully.")
print("Matched observations:", len(df))

# --------------------------------------------------
# 4. ADD COMPLEXITY INFORMATION
# --------------------------------------------------

complexity = complexity[["query_id", "complexity"]]

df = df.merge(
    complexity,
    on="query_id",
    how="left",
    validate="many_to_one"
)

# --------------------------------------------------
# 5. CALCULATE ERRORS
# --------------------------------------------------

df["residual_ms"] = (
    df["predicted_execution_time"]
    - df["actual_execution_time"]
)

df["absolute_error_ms"] = df["residual_ms"].abs()

df["percentage_error"] = np.where(
    df["actual_execution_time"] != 0,
    (
        df["absolute_error_ms"]
        / df["actual_execution_time"]
    ) * 100,
    np.nan
)

# --------------------------------------------------
# 6. SELECT TOP 20 ERRORS
# --------------------------------------------------

top_20 = (
    df.sort_values(
        by="absolute_error_ms",
        ascending=False
    )
    .head(20)
    .copy()
)

# --------------------------------------------------
# 7. ADD SQL TEXT IF AVAILABLE
# --------------------------------------------------

if QUERY_FILE.exists():

    queries = pd.read_csv(QUERY_FILE)

    if {"query_id", "sql_text"}.issubset(queries.columns):

        top_20 = top_20.merge(
            queries[["query_id", "sql_text"]],
            on="query_id",
            how="left",
            validate="many_to_one"
        )

# --------------------------------------------------
# 8. SELECT IMPORTANT COLUMNS
# --------------------------------------------------

summary_columns = [
    "query_id",
    "complexity",
    "actual_execution_time",
    "predicted_execution_time",
    "residual_ms",
    "absolute_error_ms",
    "percentage_error"
]

if "sql_text" in top_20.columns:
    summary_columns.append("sql_text")

print("\nTOP 20 OBSERVATIONS WITH LARGEST ERRORS")
print("-" * 75)

print(
    top_20[summary_columns].to_string(
        index=False,
        float_format=lambda x: f"{x:,.3f}"
    )
)

# --------------------------------------------------
# 9. DISPLAY FEATURE VALUES
# --------------------------------------------------

excluded_columns = [
    "query_id",
    "execution_time",
    "actual_execution_time",
    "predicted_execution_time",
    "complexity",
    "residual_ms",
    "absolute_error_ms",
    "percentage_error",
    "sql_text"
]

feature_columns = [
    column
    for column in validation.columns
    if column not in excluded_columns
    and column in top_20.columns
]

print("\nFEATURE VALUES OF TOP 20 OBSERVATIONS")
print("-" * 75)

print(
    top_20[
        ["query_id", "absolute_error_ms"] + feature_columns
    ].to_string(
        index=False,
        float_format=lambda x: f"{x:,.3f}"
    )
)

# --------------------------------------------------
# 10. SAVE RESULTS
# --------------------------------------------------

summary_file = OUTPUT_DIR / "top_20_error_summary.csv"
features_file = OUTPUT_DIR / "top_20_error_features.csv"

top_20[summary_columns].to_csv(
    summary_file,
    index=False
)

top_20[
    ["query_id", "absolute_error_ms"] + feature_columns
].to_csv(
    features_file,
    index=False
)

print("\nAnalysis completed successfully.")

print("\nSaved files:")
print(summary_file)
print(features_file)
