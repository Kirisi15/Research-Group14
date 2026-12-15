
import pandas as pd
import numpy as np

from pathlib import Path

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


# --------------------------------------------------
# 1. PATH CONFIGURATION
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parents[2]

DATA_PATH = BASE_DIR / "data/output/final_dataset_resolved.csv"

OUTPUT_DIR = (
    BASE_DIR
    / "data/output/modeling/model_results/machine_generalisation"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# --------------------------------------------------
# 2. MACHINE NAME STANDARDISATION
# --------------------------------------------------

MAC_NAMES = [
    "Jashvanths-MacBook-Air.local",
    "Mac"
]


# --------------------------------------------------
# 3. FEATURE CONFIGURATIONS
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

ALL_FEATURES = (
    SEMANTIC_FEATURES
    + PLAN_FEATURES
    + SYSTEM_FEATURES
)

FEATURES_WITHOUT_DISK = [
    feature for feature in ALL_FEATURES
    if feature not in ["disk_read_bytes", "disk_write_bytes"]
]


# --------------------------------------------------
# 4. LOAD DATASET
# --------------------------------------------------

print("=" * 75)
print("LEAVE-ONE-MACHINE-OUT GENERALISATION EXPERIMENT")
print("=" * 75)

df = pd.read_csv(DATA_PATH)

print("\nOriginal dataset shape:", df.shape)


# --------------------------------------------------
# 5. STANDARDISE MACHINE NAMES
# --------------------------------------------------

df["machine_name"] = df["machine_name"].replace({
    "Jashvanths-MacBook-Air.local": "Mac"
})

print("\nMachine distribution after standardisation:")

machine_counts = df["machine_name"].value_counts()

print(machine_counts.to_string())

print("\nTotal physical machines:", df["machine_name"].nunique())

assert df["machine_name"].nunique() == 4

assert df["machine_name"].notna().all()

print("\nMachine standardisation successful.")



# --------------------------------------------------
# 6. RUN LEAVE-ONE-MACHINE-OUT EXPERIMENTS
# --------------------------------------------------

results = []

machines = sorted(df["machine_name"].unique())

for held_out_machine in machines:

    print("\n" + "=" * 75)
    print("HELD-OUT MACHINE:", held_out_machine)
    print("=" * 75)

    # Split by machine
    train_df = df[
        df["machine_name"] != held_out_machine
    ].copy()

    test_df = df[
        df["machine_name"] == held_out_machine
    ].copy()

    print("Training observations:", len(train_df))
    print("Testing observations:", len(test_df))

    # Confirm no machine overlap
    assert held_out_machine not in train_df["machine_name"].unique()
    assert set(train_df["machine_name"].unique()).isdisjoint(
        set(test_df["machine_name"].unique())
    )

    y_train = train_df["execution_time"]
    y_test = test_df["execution_time"]

    # Evaluate both feature configurations
    configurations = {
        "All_Features": ALL_FEATURES,
        "Without_Disk_Counters": FEATURES_WITHOUT_DISK
    }

    for config_name, selected_features in configurations.items():

        print("\nConfiguration:", config_name)

        X_train = train_df[selected_features]
        X_test = test_df[selected_features]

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

        # Train using the other three machines
        model_pipeline.fit(X_train, y_train)

        # Evaluate on the unseen machine
        predictions = model_pipeline.predict(X_test)

        mae = mean_absolute_error(y_test, predictions)

        rmse = np.sqrt(
            mean_squared_error(y_test, predictions)
        )

        r2 = r2_score(y_test, predictions)

        print(f"MAE:  {mae:,.4f} ms")
        print(f"RMSE: {rmse:,.4f} ms")
        print(f"R2:   {r2:.6f}")

        results.append({
            "held_out_machine": held_out_machine,
            "configuration": config_name,
            "training_machines": len(train_df["machine_name"].unique()),
            "training_observations": len(train_df),
            "test_observations": len(test_df),
            "MAE": mae,
            "RMSE": rmse,
            "R2": r2
        })

# --------------------------------------------------
# 7. SAVE RESULTS
# --------------------------------------------------

results_df = pd.DataFrame(results)

results_path = OUTPUT_DIR / "machine_generalisation_results.csv"

results_df.to_csv(
    results_path,
    index=False
)

print("\n" + "=" * 75)
print("LEAVE-ONE-MACHINE-OUT RESULTS")
print("=" * 75)

print(
    results_df.to_string(
        index=False,
        float_format=lambda x: f"{x:,.4f}"
    )
)

print("\nResults saved to:")
print(results_path)

print("\nMachine generalisation experiment completed successfully.")