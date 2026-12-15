from sklearn.inspection import permutation_importance
import joblib
import numpy as np
import pandas as pd
from pathlib import Path

# --------------------------------------------------
# 1. PATH CONFIGURATION
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parents[2]

MODEL_PATH = (
    BASE_DIR
    / "data/output/modeling/model_results/saved_models"
    / "A_all_features__Random_Forest__Original.joblib"
)

OUTPUT_DIR = (
    BASE_DIR
    / "data/output/modeling/model_results/validation_analysis"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# --------------------------------------------------
# 2. LOAD TRAINED MODEL
# --------------------------------------------------

print("=" * 75)
print("RANDOM FOREST FEATURE IMPORTANCE ANALYSIS")
print("=" * 75)

pipeline = joblib.load(MODEL_PATH)

preprocessor = pipeline.named_steps["preprocessor"]
random_forest = pipeline.named_steps["model"]

print("\nModel loaded successfully.")
print("Model:", type(random_forest).__name__)

# --------------------------------------------------
# 3. EXTRACT FEATURE NAMES
# --------------------------------------------------

feature_names = preprocessor.get_feature_names_out()

importance_values = random_forest.feature_importances_

print("\nNumber of processed features:", len(feature_names))
print("Number of importance values:", len(importance_values))

# --------------------------------------------------
# 4. CREATE FEATURE IMPORTANCE TABLE
# --------------------------------------------------

importance_df = pd.DataFrame({
    "feature": feature_names,
    "importance": importance_values
})

importance_df = importance_df.sort_values(
    by="importance",
    ascending=False
).reset_index(drop=True)

importance_df["rank"] = np.arange(1, len(importance_df) + 1)

importance_df = importance_df[
    ["rank", "feature", "importance"]
]

print("\nTOP 20 RANDOM FOREST FEATURES")
print("-" * 75)

print(
    importance_df.head(20).to_string(
        index=False,
        float_format=lambda x: f"{x:.6f}"
    )
)

# --------------------------------------------------
# 5. SAVE RESULTS
# --------------------------------------------------

output_path = OUTPUT_DIR / "random_forest_feature_importance.csv"

importance_df.to_csv(output_path, index=False)

print("\nAnalysis completed.")
print("Saved:", output_path)


# --------------------------------------------------
# 6. PERMUTATION IMPORTANCE
# --------------------------------------------------

print("\n" + "=" * 75)
print("PERMUTATION IMPORTANCE ANALYSIS")
print("=" * 75)

VALIDATION_PATH = (
    BASE_DIR
    / "data/output/modeling/A_all_features/validation.csv"
)

validation_df = pd.read_csv(VALIDATION_PATH)

# Separate predictors and target
X_validation = validation_df.drop(
    columns=["execution_time", "query_id"]
)

y_validation = validation_df["execution_time"]

print("\nValidation observations:", len(X_validation))
print("Input features:", len(X_validation.columns))

# Calculate baseline MAE
baseline_predictions = pipeline.predict(X_validation)

from sklearn.metrics import mean_absolute_error

baseline_mae = mean_absolute_error(
    y_validation,
    baseline_predictions
)

print(f"Baseline validation MAE: {baseline_mae:,.4f} ms")

# Calculate permutation importance
print("\nCalculating permutation importance...")
print("Repeats: 5")
print("Scoring: Negative Mean Absolute Error")

permutation_result = permutation_importance(
    estimator=pipeline,
    X=X_validation,
    y=y_validation,
    scoring="neg_mean_absolute_error",
    n_repeats=5,
    random_state=42,
    n_jobs=1
)

# Create results table
permutation_df = pd.DataFrame({
    "feature": X_validation.columns,
    "importance_mean": permutation_result.importances_mean,
    "importance_std": permutation_result.importances_std
})

permutation_df = permutation_df.sort_values(
    by="importance_mean",
    ascending=False
).reset_index(drop=True)

permutation_df["rank"] = np.arange(
    1, len(permutation_df) + 1
)

permutation_df = permutation_df[
    ["rank", "feature", "importance_mean", "importance_std"]
]

print("\nTOP 20 PERMUTATION IMPORTANCE FEATURES")
print("-" * 75)

print(
    permutation_df.head(20).to_string(
        index=False,
        float_format=lambda x: f"{x:,.6f}"
    )
)

# Save results
permutation_output_path = (
    OUTPUT_DIR / "permutation_feature_importance.csv"
)

permutation_df.to_csv(
    permutation_output_path,
    index=False
)

print("\nPermutation importance completed.")
print("Saved:", permutation_output_path)
