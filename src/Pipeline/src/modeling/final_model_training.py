
# ============================================================
# SQL QUERY PERFORMANCE PREDICTION
# FINAL V1 MODEL TRAINING
# ============================================================

import json
import hashlib
from pathlib import Path
from datetime import datetime, timezone

import joblib
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder


# ============================================================
# CONFIGURATION
# ============================================================

RANDOM_STATE = 42

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATA_PATH = PROJECT_ROOT / "data/output/cleaned_dataset.csv"

MODEL_DIR = PROJECT_ROOT / "data/output/saved_models/v1"

MODEL_PATH = MODEL_DIR / "model.joblib"
METADATA_PATH = MODEL_DIR / "model_metadata.json"


# ============================================================
# FEATURE DEFINITIONS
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

features = (
    semantic_features
    + plan_features
    + system_features
)

TARGET = "execution_time"


# ============================================================
# LOAD DATASET
# ============================================================

print("=" * 65)
print("FINAL V1 MODEL TRAINING")
print("=" * 65)

if not DATA_PATH.exists():
    raise FileNotFoundError(f"Dataset not found: {DATA_PATH}")

df = pd.read_csv(DATA_PATH)

print("\nDataset loaded successfully")
print("Dataset shape:", df.shape)

required_columns = features + [TARGET]

missing_columns = [
    column for column in required_columns
    if column not in df.columns
]

if missing_columns:
    raise ValueError(
        f"Missing required columns: {missing_columns}"
    )

if df[required_columns].isnull().all().any():
    raise ValueError("One or more required columns are entirely missing.")

if (df[TARGET] < 0).any():
    raise ValueError("Negative execution times found.")

X = df[features].copy()
y = df[TARGET].copy()


# ============================================================
# PREPROCESSING
# ============================================================

categorical_features = ["node_type"]

numerical_features = [
    feature for feature in features
    if feature not in categorical_features
]

numerical_transformer = Pipeline(
    steps=[
        ("imputer", SimpleImputer(strategy="median"))
    ]
)

categorical_transformer = Pipeline(
    steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore"))
    ]
)

preprocessor = ColumnTransformer(
    transformers=[
        ("num", numerical_transformer, numerical_features),
        ("cat", categorical_transformer, categorical_features)
    ]
)


# ============================================================
# RANDOM FOREST MODEL
# ============================================================

model = RandomForestRegressor(
    n_estimators=200,
    random_state=RANDOM_STATE,
    n_jobs=-1
)


# ============================================================
# COMPLETE PIPELINE
# ============================================================

final_pipeline = Pipeline(
    steps=[
        ("preprocessor", preprocessor),
        ("model", model)
    ]
)


# ============================================================
# TRAIN ON COMPLETE V1 DATASET
# ============================================================

print("\nTraining configuration")
print("Feature group: E_All_Features")
print("Model: Random Forest")
print("Target: Original execution_time")
print("Number of features:", len(features))
print("Training rows:", len(X))

print("\nTraining started...")

final_pipeline.fit(X, y)

print("Training completed successfully.")


# ============================================================
# SAVE MODEL
# ============================================================

MODEL_DIR.mkdir(parents=True, exist_ok=True)

joblib.dump(final_pipeline, MODEL_PATH)

print("\nModel saved:")
print(MODEL_PATH)


# ============================================================
# DATASET FINGERPRINT
# ============================================================

dataset_hash = hashlib.sha256(
    DATA_PATH.read_bytes()
).hexdigest()


# ============================================================
# SAVE MODEL METADATA
# ============================================================

metadata = {
    "model_version": "V1",
    "model_name": "RandomForestRegressor",
    "feature_group": "E_All_Features",
    "target_variable": TARGET,
    "target_transformation": "Original",
    "training_rows": int(len(df)),
    "unique_query_groups": int(df["query_id"].nunique()),
    "features": features,
    "categorical_features": categorical_features,
    "model_parameters": {
        "n_estimators": 200,
        "random_state": RANDOM_STATE,
        "n_jobs": -1
    },
    "dataset_path": str(DATA_PATH),
    "dataset_sha256": dataset_hash,
    "trained_at_utc": datetime.now(timezone.utc).isoformat(),
    "cross_validation_metrics": {
        "folds": 5,
        "mae_mean_ms": 48.332009217174566,
        "mae_std_ms": 30.77296601083867,
        "rmse_mean_ms": 673.3836920053087,
        "rmse_std_ms": 534.4344355192437,
        "r2_mean": -0.10633319726315169,
        "r2_std": 1.0953802724500032
    }
}

with open(METADATA_PATH, "w", encoding="utf-8") as file:
    json.dump(metadata, file, indent=4)

print("\nMetadata saved:")
print(METADATA_PATH)

print("\n" + "=" * 65)
print("FINAL V1 MODEL CREATED SUCCESSFULLY")
print("=" * 65)
