from pathlib import Path

import joblib
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]

MODEL_PATH = (
    PROJECT_ROOT
    / "data/output/saved_models/v1/model.joblib"
)

DATA_PATH = (
    PROJECT_ROOT
    / "data/output/cleaned_dataset.csv"
)

# Load saved model
model = joblib.load(MODEL_PATH)
print("Model loaded successfully.")

# Load dataset
df = pd.read_csv(DATA_PATH)

# Select the same 24 features used during training
features = [
    # Semantic features
    "join_count",
    "where_count",
    "group_by_count",
    "order_by_count",
    "subquery_count",
    "query_length",
    "aggregate_count",
    "distinct_count",
    "condition_count",
    "table_count",

    # Query plan features
    "seq_scan_count",
    "index_scan_count",
    "hash_join_count",
    "nested_loop_count",
    "merge_join_count",
    "sort_count",
    "aggregate_node_count",
    "total_nodes",
    "plan_rows",
    "node_type",

    # System metrics
    "cpu_percent",
    "memory_used_mb",
    "disk_read_bytes",
    "disk_write_bytes"
]

X_sample = df[features].head(5)

# Generate predictions
predictions = model.predict(X_sample)

print("\nSample predictions:")
for i, prediction in enumerate(predictions, start=1):
    print(f"Query {i}: {prediction:.4f} ms")

print("\nModel verification completed.")