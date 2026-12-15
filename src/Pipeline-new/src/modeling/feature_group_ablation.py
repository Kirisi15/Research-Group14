
import pandas as pd
import numpy as np

from pathlib import Path

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


# --------------------------------------------------
# 1. PATH CONFIGURATION
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parents[2]

DATA_DIR = BASE_DIR / "data/output/modeling/A_all_features"

OUTPUT_DIR = (
    BASE_DIR
    / "data/output/modeling/model_results/feature_ablation"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# --------------------------------------------------
# 2. FEATURE GROUPS
# --------------------------------------------------

SEMANTIC_FEATURES = [
    "join_count", "where_count", "group_by_count",
    "order_by_count", "subquery_count", "query_length",
    "aggregate_count", "distinct_count",
    "condition_count", "table_count"
]

PLAN_FEATURES = [
    "seq_scan_count", "index_scan_count",
    "hash_join_count", "nested_loop_count",
    "merge_join_count", "sort_count",
    "aggregate_node_count", "total_nodes",
    "plan_rows", "node_type"
]

SYSTEM_FEATURES = [
    "cpu_percent", "memory_used_mb",
    "disk_read_bytes", "disk_write_bytes"
]


# --------------------------------------------------
# 3. EXPERIMENT CONFIGURATIONS
# --------------------------------------------------

SYSTEM_WITHOUT_DISK = [
    "cpu_percent",
    "memory_used_mb"
]

EXPERIMENTS = {
    "Semantic_Only": SEMANTIC_FEATURES,

    "Plan_Only": PLAN_FEATURES,

    "System_Only": SYSTEM_FEATURES,

    "Semantic_Plan": SEMANTIC_FEATURES + PLAN_FEATURES,

    "Semantic_System": SEMANTIC_FEATURES + SYSTEM_FEATURES,

    "Plan_System": PLAN_FEATURES + SYSTEM_FEATURES,

    "All_Features": (
        SEMANTIC_FEATURES
        + PLAN_FEATURES
        + SYSTEM_FEATURES
    ),

    "System_Without_Disk": SYSTEM_WITHOUT_DISK,

    "Plan_System_Without_Disk": (
        PLAN_FEATURES + SYSTEM_WITHOUT_DISK
    ),

    "All_Features_Without_Disk": (
        SEMANTIC_FEATURES
        + PLAN_FEATURES
        + SYSTEM_WITHOUT_DISK
    )
}

# --------------------------------------------------
# 4. LOAD DATASETS
# --------------------------------------------------

print("=" * 75)
print("FEATURE GROUP ABLATION EXPERIMENT")
print("=" * 75)

train_df = pd.read_csv(DATA_DIR / "train.csv")
validation_df = pd.read_csv(DATA_DIR / "validation.csv")

print("\nTraining observations:", len(train_df))
print("Validation observations:", len(validation_df))


# --------------------------------------------------
# 5. VALIDATE FEATURE GROUPS
# --------------------------------------------------

all_features = (
    SEMANTIC_FEATURES
    + PLAN_FEATURES
    + SYSTEM_FEATURES
)

assert len(all_features) == 24
assert len(set(all_features)) == 24

missing_features = set(all_features) - set(train_df.columns)

if missing_features:
    raise ValueError(
        f"Missing features in training dataset: {missing_features}"
    )

print("\nFeature group validation successful.")
print("Semantic features:", len(SEMANTIC_FEATURES))
print("Plan features:", len(PLAN_FEATURES))
print("System features:", len(SYSTEM_FEATURES))


# --------------------------------------------------
# 6. TARGET VARIABLES
# --------------------------------------------------

y_train = train_df["execution_time"]
y_validation = validation_df["execution_time"]


# --------------------------------------------------
# 7. RUN EXPERIMENTS
# --------------------------------------------------

results = []

for experiment_name, selected_features in EXPERIMENTS.items():

    print("\n" + "-" * 75)
    print("Experiment:", experiment_name)
    print("Number of features:", len(selected_features))

    X_train = train_df[selected_features]
    X_validation = validation_df[selected_features]

    numerical_features = [
        feature for feature in selected_features
        if feature != "node_type"
    ]

    categorical_features = [
        feature for feature in selected_features
        if feature == "node_type"
    ]

    transformers = [
        (
            "numerical",
            Pipeline([
                ("imputer", SimpleImputer(strategy="median"))
            ]),
            numerical_features
        )
    ]

    if categorical_features:
        transformers.append(
            (
                "categorical",
                Pipeline([
                    ("imputer", SimpleImputer(strategy="most_frequent")),
                    ("onehot", OneHotEncoder(handle_unknown="ignore"))
                ]),
                categorical_features
            )
        )

    preprocessor = ColumnTransformer(
        transformers=transformers
    )

    model_pipeline = Pipeline([
        ("preprocessor", preprocessor),
        (
            "model",
            RandomForestRegressor(
                n_estimators=200,
                random_state=42,
                n_jobs=-1
            )
        )
    ])

    # Train model
    model_pipeline.fit(X_train, y_train)

    # Validation predictions
    predictions = model_pipeline.predict(X_validation)

    # Evaluation metrics
    mae = mean_absolute_error(
        y_validation,
        predictions
    )

    rmse = np.sqrt(
        mean_squared_error(y_validation, predictions)
    )

    r2 = r2_score(
        y_validation,
        predictions
    )

    print(f"MAE:  {mae:,.4f} ms")
    print(f"RMSE: {rmse:,.4f} ms")
    print(f"R2:   {r2:.6f}")

    results.append({
        "experiment": experiment_name,
        "feature_count": len(selected_features),
        "MAE": mae,
        "RMSE": rmse,
        "R2": r2
    })


# --------------------------------------------------
# 8. SAVE RESULTS
# --------------------------------------------------

results_df = pd.DataFrame(results)

results_df = results_df.sort_values(
    by="MAE"
).reset_index(drop=True)

results_path = OUTPUT_DIR / "feature_ablation_results.csv"

results_df.to_csv(
    results_path,
    index=False
)


# --------------------------------------------------
# 9. DISPLAY FINAL COMPARISON
# --------------------------------------------------

print("\n" + "=" * 75)
print("FEATURE GROUP ABLATION RESULTS")
print("=" * 75)

print(
    results_df.to_string(
        index=False,
        float_format=lambda x: f"{x:,.4f}"
    )
)

print("\nResults saved to:")
print(results_path)

print("\nFeature group ablation completed successfully.")
