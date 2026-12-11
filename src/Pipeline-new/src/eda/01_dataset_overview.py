
from pathlib import Path
import pandas as pd

# Project paths
PROJECT_ROOT = Path(__file__).resolve().parents[2]

INPUT_FILE = PROJECT_ROOT / "data" / "output" / "final_dataset.csv"
OUTPUT_DIR = PROJECT_ROOT / "data" / "output" / "eda"


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print("Loading V2 dataset...")
    df = pd.read_csv(INPUT_FILE)

    print("\n" + "=" * 60)
    print("V2 DATASET OVERVIEW")
    print("=" * 60)

    # 1. Dataset dimensions
    print("\n1. DATASET DIMENSIONS")
    print("Rows:", len(df))
    print("Columns:", len(df.columns))

    # 2. Data types
    print("\n2. DATA TYPES")
    print(df.dtypes.to_string())

    # 3. Missing values
    print("\n3. MISSING VALUES")
    missing = df.isnull().sum()
    missing = missing[missing > 0]

    if missing.empty:
        print("No missing values found.")
    else:
        print(missing.to_string())

    # 4. Duplicate records
    print("\n4. DUPLICATE RECORDS")
    print("Exact duplicate rows:", df.duplicated().sum())

    # 5. Dataset coverage
    print("\n5. DATASET COVERAGE")
    print("Unique queries:", df["query_id"].nunique())
    print("Unique templates:", df["template_id"].nunique())
    print("Machines:", df["machine_name"].nunique())

    # 6. Records by machine
    print("\n6. RECORDS BY MACHINE")
    print(df["machine_name"].value_counts().to_string())

    # 7. Run distribution
    print("\n7. RUN DISTRIBUTION")
    print(df["run_number"].value_counts().sort_index().to_string())

    # 8. Numerical descriptive statistics
    print("\n8. NUMERICAL DESCRIPTIVE STATISTICS")
    numeric_summary = df.describe().T
    print(numeric_summary.to_string())

    numeric_summary.to_csv(OUTPUT_DIR / "numerical_summary.csv")

    # 9. Categorical feature distributions
    print("\n9. CATEGORICAL FEATURE DISTRIBUTIONS")
    for column in ["node_type", "parallel_aware"]:
        print(f"\n{column}:")
        print(df[column].value_counts(dropna=False).to_string())

    # 10. Save dataset information
    overview = pd.DataFrame({
        "property": [
            "Total records",
            "Total columns",
            "Unique queries",
            "Unique templates",
            "Machines",
            "Missing values",
            "Duplicate records",
        ],
        "value": [
            len(df),
            len(df.columns),
            df["query_id"].nunique(),
            df["template_id"].nunique(),
            df["machine_name"].nunique(),
            int(df.isnull().sum().sum()),
            int(df.duplicated().sum()),
        ],
    })

    overview.to_csv(OUTPUT_DIR / "dataset_overview.csv", index=False)

    print("\n" + "=" * 60)
    print("DATASET OVERVIEW COMPLETED")
    print("Output directory:", OUTPUT_DIR)
    print("=" * 60)


if __name__ == "__main__":
    main()
