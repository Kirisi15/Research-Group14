
# ============================================================
# SQL QUERY PERFORMANCE PREDICTION
# V2 - MODEL TRAINING PIPELINE
# ============================================================

import json
import joblib
import numpy as np
import pandas as pd

from pathlib import Path

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer

from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from xgboost import XGBRegressor

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)


# ============================================================
# 1. CONFIGURATION
# ============================================================

RANDOM_STATE = 42

BASE_DIR = Path(__file__).resolve().parents[2]

MODELING_DIR = BASE_DIR / "data" / "output" / "modeling"

OUTPUT_DIR = MODELING_DIR / "model_results"
MODEL_DIR = OUTPUT_DIR / "saved_models"
PREDICTION_DIR = OUTPUT_DIR / "validation_predictions"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
MODEL_DIR.mkdir(parents=True, exist_ok=True)
PREDICTION_DIR.mkdir(parents=True, exist_ok=True)

TARGET = "execution_time"
ID_COLUMN = "query_id"
CATEGORICAL_FEATURES = ["node_type"]

print("=" * 75)
print("SQL QUERY PERFORMANCE PREDICTION")
print("V2 - MODEL TRAINING PIPELINE")
print("=" * 75)

print("Random state:", RANDOM_STATE)
print("Modeling directory:", MODELING_DIR)
print("Output directory:", OUTPUT_DIR)


# ============================================================
# 2. FEATURE DEFINITIONS
# ============================================================

semantic_features = [
    "join_count",
    "where_count",
    "group_by_count",
    "order_by_count",
    "subquery_count",
    "query_length",
    "aggregate_count",
    "distinct_count",
    "condition_count",
    "table_count"
]

plan_features = [
    "seq_scan_count",
    "index_scan_count",
    "hash_join_count",
    "nested_loop_count",
    "merge_join_count",
    "sort_count",
    "aggregate_node_count",
    "total_nodes",
    "plan_rows",
    "node_type"
]

system_features = [
    "cpu_percent",
    "memory_used_mb",
    "disk_read_bytes",
    "disk_write_bytes"
]

# Configuration A: All available features
features_A = (
    semantic_features
    + plan_features
    + system_features
)

# Configuration B: Without cumulative disk counters
features_B = (
    semantic_features
    + plan_features
    + [
        "cpu_percent",
        "memory_used_mb"
    ]
)

feature_configurations = {
    "A_all_features": features_A,
    "B_without_disk_counters": features_B
}

print("\nFEATURE CONFIGURATIONS")
print("-" * 75)

for config_name, features in feature_configurations.items():
    print(f"{config_name}: {len(features)} predictors")


# ============================================================
# 3. LOAD TRAINING AND VALIDATION DATA
# ============================================================

def load_partition(config_name, partition_name):

    file_path = (
        MODELING_DIR
        / config_name
        / f"{partition_name}.csv"
    )

    if not file_path.exists():
        raise FileNotFoundError(
            f"Dataset not found: {file_path}"
        )

    return pd.read_csv(file_path)


datasets = {}

for config_name in feature_configurations:

    train_df = load_partition(config_name, "train")
    validation_df = load_partition(config_name, "validation")

    datasets[config_name] = {
        "train": train_df,
        "validation": validation_df
    }

    print(f"\n{config_name}")
    print("Training rows:", len(train_df))
    print("Validation rows:", len(validation_df))

    # Check required columns
    required_columns = (
        feature_configurations[config_name]
        + [TARGET, ID_COLUMN]
    )

    for column in required_columns:
        if column not in train_df.columns:
            raise ValueError(
                f"Missing training column: {column}"
            )

        if column not in validation_df.columns:
            raise ValueError(
                f"Missing validation column: {column}"
            )

    # Ensure the target is valid for log1p
    if (train_df[TARGET] < 0).any():
        raise ValueError("Negative training target found.")

    if (validation_df[TARGET] < 0).any():
        raise ValueError("Negative validation target found.")

    # Verify no query leakage
    train_groups = set(train_df[ID_COLUMN])
    validation_groups = set(validation_df[ID_COLUMN])

    overlap = train_groups.intersection(validation_groups)

    if overlap:
        raise ValueError(
            f"Query leakage detected in {config_name}: "
            f"{len(overlap)} overlapping query IDs."
        )

    print("Overlapping query IDs:", len(overlap))


# ============================================================
# 4. PREPROCESSING
# ============================================================

def create_preprocessor(features, scale_numeric=False):

    categorical_features = [
        feature
        for feature in features
        if feature in CATEGORICAL_FEATURES
    ]

    numerical_features = [
        feature
        for feature in features
        if feature not in categorical_features
    ]

    numerical_steps = [
        ("imputer", SimpleImputer(strategy="median"))
    ]

    if scale_numeric:
        numerical_steps.append(
            ("scaler", StandardScaler())
        )

    numerical_transformer = Pipeline(
        steps=numerical_steps
    )

    transformers = [
        (
            "numerical",
            numerical_transformer,
            numerical_features
        )
    ]

    if categorical_features:

        categorical_transformer = Pipeline(
            steps=[
                (
                    "imputer",
                    SimpleImputer(strategy="most_frequent")
                ),
                (
                    "encoder",
                    OneHotEncoder(handle_unknown="ignore")
                )
            ]
        )

        transformers.append(
            (
                "categorical",
                categorical_transformer,
                categorical_features
            )
        )

    return ColumnTransformer(
        transformers=transformers
    )


# ============================================================
# 5. MODEL DEFINITIONS
# ============================================================

def create_model(model_name):

    if model_name == "Linear_Regression":

        return LinearRegression()

    elif model_name == "Random_Forest":

        return RandomForestRegressor(
            n_estimators=200,
            random_state=RANDOM_STATE,
            n_jobs=-1
        )

    elif model_name == "XGBoost":

        return XGBRegressor(
            n_estimators=200,
            learning_rate=0.05,
            max_depth=6,
            random_state=RANDOM_STATE,
            n_jobs=-1,
            objective="reg:squarederror"
        )

    else:
        raise ValueError(
            f"Unknown model: {model_name}"
        )


model_names = [
    "Linear_Regression",
    "Random_Forest",
    "XGBoost"
]

target_transformations = [
    "Original",
    "Log1p"
]

print("\nMODELS")
print("-" * 75)

for model_name in model_names:
    print(model_name)


# ============================================================
# 6. MODEL TRAINING AND VALIDATION
# ============================================================

results = []

experiment_number = 0

total_experiments = (
    len(feature_configurations)
    * len(model_names)
    * len(target_transformations)
)

print("\n" + "=" * 75)
print("STARTING MODEL TRAINING")
print("Total experiments:", total_experiments)
print("=" * 75)


for config_name, features in feature_configurations.items():

    train_df = datasets[config_name]["train"]
    validation_df = datasets[config_name]["validation"]

    X_train = train_df[features]
    X_validation = validation_df[features]

    y_train = train_df[TARGET]
    y_validation = validation_df[TARGET]

    numerical_features = [
        feature
        for feature in features
        if feature not in CATEGORICAL_FEATURES
    ]

    print(f"\nFEATURE CONFIGURATION: {config_name}")
    print("-" * 75)

    for target_type in target_transformations:

        if target_type == "Original":
            y_train_target = y_train.copy()

        else:
            y_train_target = np.log1p(y_train)

        for model_name in model_names:

            experiment_number += 1

            print(
                f"\nExperiment {experiment_number}/{total_experiments}"
            )

            print("Configuration:", config_name)
            print("Target transformation:", target_type)
            print("Model:", model_name)

            # Standardise numerical features only for Linear Regression
            scale_numeric = (
                model_name == "Linear_Regression"
            )

            preprocessor = create_preprocessor(
                features,
                scale_numeric=scale_numeric
            )

            # Create a fresh estimator for every experiment
            estimator = create_model(model_name)

            pipeline = Pipeline(
                steps=[
                    ("preprocessor", preprocessor),
                    ("model", estimator)
                ]
            )

            # Fit using training data only
            pipeline.fit(
                X_train,
                y_train_target
            )

            # Predict validation data
            predictions = pipeline.predict(
                X_validation
            )

            # Convert log predictions back to milliseconds
            if target_type == "Log1p":
                predictions = np.expm1(predictions)

            # Prevent negative execution-time predictions
            predictions = np.maximum(predictions, 0)

            # Validation metrics in milliseconds
            mae = mean_absolute_error(
                y_validation,
                predictions
            )

            rmse = np.sqrt(
                mean_squared_error(
                    y_validation,
                    predictions
                )
            )

            r2 = r2_score(
                y_validation,
                predictions
            )

            # Unique experiment identifier
            experiment_id = (
                f"{config_name}__"
                f"{model_name}__"
                f"{target_type}"
            )

            # Save trained pipeline
            model_path = (
                MODEL_DIR
                / f"{experiment_id}.joblib"
            )

            joblib.dump(
                pipeline,
                model_path
            )

            # Save validation predictions
            prediction_df = pd.DataFrame({
                "query_id": validation_df[ID_COLUMN].values,
                "actual_execution_time": y_validation.values,
                "predicted_execution_time": predictions
            })

            prediction_path = (
                PREDICTION_DIR
                / f"{experiment_id}_predictions.csv"
            )

            prediction_df.to_csv(
                prediction_path,
                index=False
            )

            # Record experiment results
            results.append({
                "Experiment_ID": experiment_id,
                "Feature_Configuration": config_name,
                "Number_of_Features": len(features),
                "Model": model_name,
                "Target_Transformation": target_type,
                "MAE_ms": mae,
                "RMSE_ms": rmse,
                "R2": r2,
                "Model_Path": str(model_path)
            })

            print(f"MAE:  {mae:.4f} ms")
            print(f"RMSE: {rmse:.4f} ms")
            print(f"R2:   {r2:.4f}")

            print("Model saved:", model_path.name)


# ============================================================
# 7. SAVE MODEL COMPARISON RESULTS
# ============================================================

results_df = pd.DataFrame(results)

results_path = (
    OUTPUT_DIR
    / "model_comparison_results.csv"
)

results_df.to_csv(
    results_path,
    index=False
)


# ============================================================
# 8. SAVE EXPERIMENT CONFIGURATION
# ============================================================

metadata = {
    "random_state": RANDOM_STATE,
    "target": TARGET,
    "grouping_identifier": ID_COLUMN,
    "feature_configurations": {
        name: features
        for name, features in feature_configurations.items()
    },
    "models": model_names,
    "target_transformations": target_transformations,
    "total_experiments": total_experiments,
    "training_partition": "train.csv",
    "validation_partition": "validation.csv",
    "test_partition_used": False,
    "evaluation_metrics": [
        "MAE_ms",
        "RMSE_ms",
        "R2"
    ]
}

metadata_path = (
    OUTPUT_DIR
    / "experiment_metadata.json"
)

with open(metadata_path, "w", encoding="utf-8") as file:
    json.dump(metadata, file, indent=4)


# ============================================================
# 9. FINAL SUMMARY
# ============================================================

print("\n" + "=" * 75)
print("MODEL TRAINING COMPLETED")
print("=" * 75)

print("Total experiments completed:", len(results_df))

print("\nMODEL COMPARISON RESULTS")
print("-" * 75)

print(
    results_df[
        [
            "Feature_Configuration",
            "Model",
            "Target_Transformation",
            "MAE_ms",
            "RMSE_ms",
            "R2"
        ]
    ].to_string(index=False)
)

print("\nResults saved to:")
print(results_path)

print("\nExperiment metadata saved to:")
print(metadata_path)

print("\nTrained models saved in:")
print(MODEL_DIR)

print("\nValidation predictions saved in:")
print(PREDICTION_DIR)

print("\nThe test partition was not used.")
