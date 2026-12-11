
from pathlib import Path
import re
import pandas as pd

# ============================================================
# PATHS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

QUERIES_FILE = PROJECT_ROOT / "data" / "input" / "queries.csv"
DATASET_FILE = PROJECT_ROOT / "data" / "output" / "final_dataset.csv"

OUTPUT_DIR = PROJECT_ROOT / "data" / "output" / "eda"
OUTPUT_FILE = OUTPUT_DIR / "query_complexity.csv"
SUMMARY_FILE = OUTPUT_DIR / "complexity_summary.csv"

# ============================================================
# LOAD DATA
# ============================================================

print("=" * 70)
print("V2 QUERY COMPLEXITY ANALYSIS")
print("=" * 70)

queries_df = pd.read_csv(QUERIES_FILE)
dataset_df = pd.read_csv(DATASET_FILE)

print(f"Query definitions: {len(queries_df):,}")
print(f"Execution observations: {len(dataset_df):,}")

# ============================================================
# VALIDATE COLUMNS
# ============================================================

if not {"query_id", "sql_text"}.issubset(queries_df.columns):
    raise ValueError("queries.csv must contain query_id and sql_text.")

if not {"query_id", "execution_time"}.issubset(dataset_df.columns):
    raise ValueError(
        "final_dataset.csv must contain query_id and execution_time."
    )

if queries_df["query_id"].duplicated().any():
    raise ValueError("Duplicate query_id values found in queries.csv.")

# ============================================================
# NORMALIZE SQL
# ============================================================

def normalize_sql(sql):
    if pd.isna(sql):
        return ""

    sql = str(sql).lower()
    sql = re.sub(r"--.*?$", " ", sql, flags=re.MULTILINE)
    sql = re.sub(r"/\*.*?\*/", " ", sql, flags=re.DOTALL)
    sql = re.sub(r"\s+", " ", sql)

    return sql.strip()


queries_df["normalized_query"] = (
    queries_df["sql_text"].apply(normalize_sql)
)

# ============================================================
# COMPLEXITY FEATURE FUNCTIONS
# Same logic as V1
# ============================================================

def count_joins(sql):
    return len(re.findall(r"\bjoin\b", sql))


def count_subqueries(sql):
    select_count = len(re.findall(r"\bselect\b", sql))
    return max(0, select_count - 1)


def count_ctes(sql):
    return len(re.findall(r"\bwith\b", sql))


def count_group_by(sql):
    return len(re.findall(r"\bgroup\s+by\b", sql))


def count_having(sql):
    return len(re.findall(r"\bhaving\b", sql))


def count_window_functions(sql):
    return len(re.findall(r"\bover\s*\(", sql))


def count_set_operations(sql):
    return len(re.findall(r"\bunion\b|\bintersect\b|\bexcept\b", sql))


def count_exists(sql):
    return len(re.findall(r"\bexists\s*\(", sql))


def count_distinct(sql):
    return len(re.findall(r"\bdistinct\b", sql))


def count_order_by(sql):
    return len(re.findall(r"\border\s+by\b", sql))


def count_case(sql):
    return len(re.findall(r"\bcase\b", sql))


def count_aggregations(sql):
    return len(re.findall(r"\b(sum|avg|count|min|max)\s*\(", sql))


def count_tables(sql):
    tables = set()

    from_matches = re.findall(
        r"\bfrom\s+([a-zA-Z_][\w.]*)", sql
    )
    join_matches = re.findall(
        r"\bjoin\s+([a-zA-Z_][\w.]*)", sql
    )

    for table in from_matches + join_matches:
        tables.add(table.lower())

    return len(tables)


def calculate_nesting_depth(sql):
    current_depth = 0
    max_depth = 0

    for char in sql:
        if char == "(":
            current_depth += 1
            max_depth = max(max_depth, current_depth)
        elif char == ")":
            current_depth = max(0, current_depth - 1)

    return max_depth


# ============================================================
# EXTRACT COMPLEXITY FEATURES
# ============================================================

print("\nExtracting structural complexity features...")

feature_functions = {
    "join_count": count_joins,
    "subquery_count": count_subqueries,
    "cte_count": count_ctes,
    "group_by_count": count_group_by,
    "having_count": count_having,
    "window_function_count": count_window_functions,
    "set_operation_count": count_set_operations,
    "exists_count": count_exists,
    "distinct_count": count_distinct,
    "order_by_count": count_order_by,
    "case_count": count_case,
    "aggregate_count": count_aggregations,
    "table_count": count_tables,
    "max_nesting_depth": calculate_nesting_depth,
}

for feature, function in feature_functions.items():
    queries_df[feature] = queries_df["normalized_query"].apply(function)

queries_df["query_length"] = queries_df["normalized_query"].str.len()

# ============================================================
# STRUCTURAL COMPLEXITY SCORE
# Same weights as V1
# ============================================================

queries_df["complexity_score"] = (
    queries_df["table_count"].sub(1).clip(lower=0)
    + 1.5 * queries_df["join_count"]
    + 2.0 * queries_df["subquery_count"]
    + 2.0 * queries_df["cte_count"]
    + 0.5 * queries_df["aggregate_count"]
    + queries_df["group_by_count"]
    + queries_df["having_count"]
    + 2.5 * queries_df["window_function_count"]
    + 2.5 * queries_df["set_operation_count"]
    + 2.0 * queries_df["exists_count"]
    + 0.5 * queries_df["distinct_count"]
    + 0.5 * queries_df["order_by_count"]
    + 0.5 * queries_df["case_count"]
    + (queries_df["max_nesting_depth"] - 2).clip(lower=0)
)

# ============================================================
# COMPLEXITY CLASSIFICATION
# Same thresholds as V1
# ============================================================

def classify_complexity(score):
    if score <= 4:
        return "Simple"
    elif score <= 9:
        return "Intermediate"
    else:
        return "Complex"


queries_df["complexity"] = (
    queries_df["complexity_score"].apply(classify_complexity)
)

queries_df["base_query_id"] = queries_df["query_id"].str.extract(
    r"^(Q\d+)_V\d+$"
)[0]

# ============================================================
# QUERY VARIANT DISTRIBUTION
# ============================================================

categories = ["Simple", "Intermediate", "Complex"]

variant_counts = (
    queries_df["complexity"]
    .value_counts()
    .reindex(categories, fill_value=0)
)

print("\nQUERY VARIANT DISTRIBUTION")
print("-" * 70)

for category in categories:
    count = int(variant_counts[category])
    percentage = count / len(queries_df) * 100
    print(f"{category:<15}{count:>8,} ({percentage:.2f}%)")

# ============================================================
# MAP COMPLEXITY TO EXECUTION DATASET
# ============================================================

print("\nMapping complexity to execution observations...")

complexity_mapping = queries_df[
    ["query_id", "base_query_id", "complexity_score", "complexity"]
].copy()

dataset_df = dataset_df.merge(
    complexity_mapping,
    on="query_id",
    how="left",
    validate="many_to_one"
)

unmatched = int(dataset_df["complexity"].isna().sum())
print(f"Unmatched execution observations: {unmatched:,}")

if unmatched > 0:
    unmatched_ids = (
        dataset_df.loc[
            dataset_df["complexity"].isna(), "query_id"
        ]
        .drop_duplicates()
        .tolist()
    )
    print("Unmatched query IDs:", unmatched_ids[:20])
    raise ValueError("Some execution observations could not be mapped.")

# ============================================================
# EXECUTION OBSERVATION DISTRIBUTION
# ============================================================

observation_counts = (
    dataset_df["complexity"]
    .value_counts()
    .reindex(categories, fill_value=0)
)

print("\nEXECUTION OBSERVATION DISTRIBUTION")
print("-" * 70)

for category in categories:
    count = int(observation_counts[category])
    percentage = count / len(dataset_df) * 100
    print(f"{category:<15}{count:>8,} ({percentage:.2f}%)")

# ============================================================
# SUMMARY BY COMPLEXITY
# ============================================================

summary_rows = []

for category in categories:
    query_subset = queries_df[queries_df["complexity"] == category]
    observation_subset = dataset_df[
        dataset_df["complexity"] == category
    ]

    summary_rows.append({
        "complexity": category,
        "query_variants": query_subset["query_id"].nunique(),
        "variant_percentage": (
            query_subset["query_id"].nunique()
            / queries_df["query_id"].nunique() * 100
        ),
        "execution_observations": len(observation_subset),
        "observation_percentage": (
            len(observation_subset) / len(dataset_df) * 100
        ),
        "mean_execution_time_ms": (
            observation_subset["execution_time"].mean()
        ),
        "median_execution_time_ms": (
            observation_subset["execution_time"].median()
        ),
        "std_execution_time_ms": (
            observation_subset["execution_time"].std()
        ),
        "min_execution_time_ms": (
            observation_subset["execution_time"].min()
        ),
        "max_execution_time_ms": (
            observation_subset["execution_time"].max()
        ),
    })

summary_df = pd.DataFrame(summary_rows)

print("\nCOMPLEXITY SUMMARY")
print("-" * 70)
print(summary_df.to_string(index=False, float_format=lambda x: f"{x:.3f}"))

# ============================================================
# SAVE OUTPUTS
# ============================================================

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

queries_output = queries_df.drop(columns=["normalized_query"])
queries_output.to_csv(OUTPUT_FILE, index=False)
summary_df.to_csv(SUMMARY_FILE, index=False)

print("\nOUTPUT FILES")
print(f"Query-level results: {OUTPUT_FILE}")
print(f"Summary results:     {SUMMARY_FILE}")
print("\nQuery complexity analysis completed successfully.")
