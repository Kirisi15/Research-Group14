
from pathlib import Path

import pandas as pd


# --------------------------------------------------
# PATHS
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parents[2]

MODELING_DIR = BASE_DIR / "data" / "output" / "modeling"

MANIFEST_FILE = (
    MODELING_DIR
    / "splits"
    / "query_group_split_manifest.csv"
)

DATASETS = {
    "A_all_features": MODELING_DIR / "A_all_features.csv",
    "B_without_disk_counters": (
        MODELING_DIR / "B_without_disk_counters.csv"
    ),
}

GROUP_COLUMN = "query_id"

SPLITS = ["train", "validation", "test"]


# --------------------------------------------------
# LOAD MANIFEST
# --------------------------------------------------

print("=" * 70)
print("CREATING MODELLING DATASET PARTITIONS")
print("=" * 70)

manifest = pd.read_csv(MANIFEST_FILE)

if manifest[GROUP_COLUMN].isna().any():
    raise ValueError("Manifest contains missing query IDs.")

if manifest.duplicated(GROUP_COLUMN).any():
    raise ValueError("Manifest contains duplicate query IDs.")

if not set(manifest["split"].unique()).issubset(SPLITS):
    raise ValueError("Manifest contains an unknown split name.")

print("\nManifest loaded successfully.")
print("Unique query groups:", manifest[GROUP_COLUMN].nunique())


# --------------------------------------------------
# PROCESS EACH DATASET
# --------------------------------------------------

for dataset_name, dataset_path in DATASETS.items():

    print("\n" + "=" * 70)
    print(f"PROCESSING: {dataset_name}")
    print("=" * 70)

    df = pd.read_csv(dataset_path)

    if GROUP_COLUMN not in df.columns:
        raise ValueError(
            f"{GROUP_COLUMN} missing from {dataset_name}"
        )

    if df[GROUP_COLUMN].isna().any():
        raise ValueError(
            f"Missing query IDs in {dataset_name}"
        )

    # Confirm every dataset query ID exists in manifest.
    dataset_ids = set(df[GROUP_COLUMN].unique())
    manifest_ids = set(manifest[GROUP_COLUMN].unique())

    if dataset_ids != manifest_ids:
        raise ValueError(
            f"Query ID mismatch in {dataset_name}"
        )

    # Attach split assignment.
    df_split = df.merge(
        manifest,
        on=GROUP_COLUMN,
        how="left",
        validate="many_to_one",
    )

    if df_split["split"].isna().any():
        raise ValueError(
            f"Some rows were not assigned in {dataset_name}"
        )

    output_dir = MODELING_DIR / dataset_name
    output_dir.mkdir(parents=True, exist_ok=True)

    assigned_ids = {}

    for split_name in SPLITS:

        partition = df_split[
            df_split["split"] == split_name
        ].drop(columns=["split"]).copy()

        output_file = output_dir / f"{split_name}.csv"

        partition.to_csv(output_file, index=False)

        assigned_ids[split_name] = set(
            partition[GROUP_COLUMN].unique()
        )

        print(
            f"{split_name.capitalize():12} "
            f"Rows: {len(partition):6,} | "
            f"Queries: {partition[GROUP_COLUMN].nunique():5,}"
        )

    # --------------------------------------------------
    # VALIDATION
    # --------------------------------------------------

    train_ids = assigned_ids["train"]
    validation_ids = assigned_ids["validation"]
    test_ids = assigned_ids["test"]

    assert train_ids.isdisjoint(validation_ids)
    assert train_ids.isdisjoint(test_ids)
    assert validation_ids.isdisjoint(test_ids)

    total_partition_rows = sum(
        len(pd.read_csv(output_dir / f"{split}.csv"))
        for split in SPLITS
    )

    assert total_partition_rows == len(df)

    print("\nValidation passed:")
    print("- No query group overlap.")
    print("- All observations preserved.")
    print("- All query groups assigned exactly once.")


# --------------------------------------------------
# COMPLETION
# --------------------------------------------------

print("\n" + "=" * 70)
print("ALL MODELLING PARTITIONS CREATED SUCCESSFULLY")
print("=" * 70)
