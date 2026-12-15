
from pathlib import Path

import pandas as pd
from sklearn.model_selection import GroupShuffleSplit


# --------------------------------------------------
# PATHS AND CONFIGURATION
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parents[2]

INPUT_FILE = (
    BASE_DIR
    / "data"
    / "output"
    / "final_dataset_resolved.csv"
)

OUTPUT_DIR = (
    BASE_DIR
    / "data"
    / "output"
    / "modeling"
    / "splits"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

RANDOM_STATE = 42

TEST_SIZE = 0.15
VALIDATION_SIZE = 0.15

GROUP_COLUMN = "query_id"


# --------------------------------------------------
# LOAD DATA
# --------------------------------------------------

print("=" * 70)
print("QUERY-GROUPED DATA SPLITTING")
print("=" * 70)

df = pd.read_csv(INPUT_FILE)

if GROUP_COLUMN not in df.columns:
    raise ValueError(f"Missing required column: {GROUP_COLUMN}")

if df[GROUP_COLUMN].isna().any():
    raise ValueError("query_id contains missing values.")

groups = df[GROUP_COLUMN].drop_duplicates().reset_index(drop=True)

print(f"\nTotal observations: {len(df):,}")
print(f"Unique query groups: {len(groups):,}")


# --------------------------------------------------
# SPLIT 1: TRAINING + VALIDATION / TEST
# --------------------------------------------------

print("\nCreating training/validation and test groups...")

first_split = GroupShuffleSplit(
    n_splits=1,
    test_size=TEST_SIZE,
    random_state=RANDOM_STATE,
)

remaining_indices, test_indices = next(
    first_split.split(groups, groups=groups)
)

remaining_groups = groups.iloc[remaining_indices]
test_groups = groups.iloc[test_indices]


# --------------------------------------------------
# SPLIT 2: TRAINING / VALIDATION
# --------------------------------------------------

print("Separating training and validation groups...")

validation_fraction = (
    VALIDATION_SIZE / (1 - TEST_SIZE)
)

second_split = GroupShuffleSplit(
    n_splits=1,
    test_size=validation_fraction,
    random_state=RANDOM_STATE,
)

train_indices, validation_indices = next(
    second_split.split(
        remaining_groups,
        groups=remaining_groups,
    )
)

train_groups = remaining_groups.iloc[train_indices]
validation_groups = remaining_groups.iloc[validation_indices]


# --------------------------------------------------
# CREATE SPLIT MANIFEST
# --------------------------------------------------

train_ids = set(train_groups)
validation_ids = set(validation_groups)
test_ids = set(test_groups)

manifest = pd.DataFrame({
    GROUP_COLUMN: (
        list(train_ids)
        + list(validation_ids)
        + list(test_ids)
    ),
    "split": (
        ["train"] * len(train_ids)
        + ["validation"] * len(validation_ids)
        + ["test"] * len(test_ids)
    ),
})

manifest = manifest.sort_values(
    GROUP_COLUMN
).reset_index(drop=True)


# --------------------------------------------------
# VERIFY GROUP SEPARATION
# --------------------------------------------------

assert train_ids.isdisjoint(validation_ids)
assert train_ids.isdisjoint(test_ids)
assert validation_ids.isdisjoint(test_ids)

assert len(manifest) == len(groups)
assert manifest[GROUP_COLUMN].nunique() == len(groups)


# --------------------------------------------------
# SAVE MANIFEST
# --------------------------------------------------

manifest_file = OUTPUT_DIR / "query_group_split_manifest.csv"

manifest.to_csv(
    manifest_file,
    index=False,
)


# --------------------------------------------------
# REPORT OBSERVATION DISTRIBUTION
# --------------------------------------------------

df_with_split = df.merge(
    manifest,
    on=GROUP_COLUMN,
    how="left",
    validate="many_to_one",
)

if df_with_split["split"].isna().any():
    raise ValueError("Some observations were not assigned to a split.")

print("\n" + "=" * 70)
print("SPLIT RESULTS")
print("=" * 70)

summary = (
    df_with_split
    .groupby("split")
    .agg(
        observations=("query_id", "size"),
        unique_queries=("query_id", "nunique"),
    )
    .reindex(["train", "validation", "test"])
)

summary["observation_percentage"] = (
    summary["observations"] / len(df) * 100
)

summary["query_percentage"] = (
    summary["unique_queries"] / len(groups) * 100
)

print("\nObservation and query distribution:")
print(summary.round(2).to_string())


# --------------------------------------------------
# FINAL VERIFICATION
# --------------------------------------------------

print("\nChecking query-group separation...")

for split_name in ["train", "validation", "test"]:
    count = manifest.loc[
        manifest["split"] == split_name,
        GROUP_COLUMN,
    ].nunique()

    print(f"{split_name}: {count:,} unique query groups")

print("\nAll query groups are assigned exactly once.")
print("No query_id appears in multiple splits.")

print("\nManifest saved to:")
print(manifest_file)

print("\nData splitting completed successfully.")
