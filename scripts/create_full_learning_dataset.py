from pathlib import Path

import numpy as np
import pandas as pd

from src.feature_extractor import FEATURE_COLUMNS


DATA_DIR = Path("local_data/full_2p2kw")

OUTPUT_PATH = DATA_DIR / "full_learning_dataset.csv"

KEY_COLUMNS = ["split", "path"]


# 1. Load extracted features
features = pd.read_csv(
    DATA_DIR / "full_features.csv"
)

assert len(features) == 304045
assert not features.duplicated(KEY_COLUMNS).any()


# 2. Load manifest
manifest = pd.read_csv(
    DATA_DIR / "full_manifest.csv"
)

metadata_columns = [
    "split",
    "path",
    "equipment",
    "sensor",
    "rpm",
    "kw",
    "rated_current",
    "label",
    "binary_label",
    "record_date",
    "timestamp",
    "file_sha256",
    "signal_hash",
    "estimated_session",
    "common_session",
    "hash_common_session",
    "main_train",
    "main_val",
    "main_val_no_common",
    "separate_test"
]

metadata = manifest.loc[
    manifest["is_representative"],
    metadata_columns
].copy()

assert len(metadata) == 304045
assert not metadata.duplicated(KEY_COLUMNS).any()


# 3. Merge features and metadata
dataset = features.merge(
    metadata,
    on=KEY_COLUMNS,
    how="left",
    validate="one_to_one"
)

assert len(dataset) == 304045
assert not dataset.isna().any().any()


# 4. Load sample overlap reference
sample_reference = pd.read_csv(
    DATA_DIR / "sample_overlap_reference.csv"
)

assert len(sample_reference) == 343744

assert not sample_reference.duplicated(
    KEY_COLUMNS
).any()


# 5. Merge sample overlap information
dataset = dataset.merge(
    sample_reference,
    on=KEY_COLUMNS,
    how="left",
    validate="one_to_one"
)

assert len(dataset) == 304045
assert not dataset.isna().any().any()


# 6. Load training group reference
train_groups = pd.read_csv(
    DATA_DIR / "train_group_reference.csv"
)

assert len(train_groups) == 10906

assert train_groups[
    "estimated_session"
].is_unique

assert train_groups[
    "train_group"
].nunique() == 10904


# 7. Merge training group information
dataset = dataset.merge(
    train_groups,
    on="estimated_session",
    how="left",
    validate="many_to_one"
)

# Training groups are used only for main Training
dataset["train_group"] = (
    dataset["train_group"]
    .where(dataset["main_train"])
    .astype("Int64")
)

assert dataset.loc[
    dataset["main_train"],
    "train_group"
].notna().all()

assert dataset.loc[
    ~dataset["main_train"],
    "train_group"
].isna().all()


# 8. Validate final dataset
assert len(dataset) == 304045

assert not dataset.duplicated(
    KEY_COLUMNS
).any()

assert dataset["signal_hash"].is_unique

assert np.isfinite(
    dataset[FEATURE_COLUMNS].to_numpy(
        dtype=np.float64
    )
).all()

assert dataset["binary_label"].eq(
    dataset["label"].ne("normal").astype(int)
).all()

# Only train_group may contain missing values
assert not dataset.drop(
    columns=["train_group"]
).isna().any().any()


# 9. Validate dataset partitions
assert dataset["main_train"].sum() == 253492
assert dataset["main_val"].sum() == 29741
assert dataset["main_val_no_common"].sum() == 24012

assert dataset["main_val_no_sample"].sum() == 28490

assert dataset[
    "main_val_no_common_no_sample"
].sum() == 22972

assert dataset["separate_test"].sum() == 20812

partition_count = dataset[[
    "main_train",
    "main_val",
    "separate_test"
]].sum(axis=1)

assert partition_count.eq(1).all()

assert dataset.loc[
    dataset["main_train"],
    "train_group"
].nunique() == 10904

assert dataset.loc[
    dataset["main_train"],
    "split"
].eq("Training").all()

assert dataset.loc[
    dataset["main_val"],
    "split"
].eq("Validation").all()


# 10. Print final dataset summary
print("=== Full Learning Dataset ===")

print("Rows:", len(dataset))
print("Columns:", len(dataset.columns))
print("Input features:", len(FEATURE_COLUMNS))

print("\n=== Dataset Partitions ===")

subsets = {
    "Main Training":
        dataset["main_train"],

    "Main Validation":
        dataset["main_val"],

    "Validation No Common":
        dataset["main_val_no_common"],

    "Validation No Sample":
        dataset["main_val_no_sample"],

    "Validation No Common and No Sample":
        dataset["main_val_no_common_no_sample"],

    "Separate Training":
        dataset["separate_test"]
        & dataset["split"].eq("Training"),

    "Separate Validation":
        dataset["separate_test"]
        & dataset["split"].eq("Validation")
}

for name, mask in subsets.items():

    subset = dataset[mask]

    print(f"\n{name}")
    print("Normal:", subset["binary_label"].eq(0).sum())
    print("Fault:", subset["binary_label"].eq(1).sum())
    print("Total:", len(subset))


# 11. Check old sample overlap in separate Validation
separate_val = dataset[
    dataset["separate_test"]
    & dataset["split"].eq("Validation")
]

print("\n=== Separate Validation Sample Overlap ===")

print(
    separate_val.groupby([
        "label",
        "sample_signal_match"
    ]).size().to_string()
)


# 12. Print training group information
print("\n=== Training Groups ===")

main_train = dataset[
    dataset["main_train"]
]

print(
    "Training sessions:",
    main_train["estimated_session"].nunique()
)

print(
    "Training groups:",
    main_train["train_group"].nunique()
)

print(
    "Largest group:",
    main_train.groupby("train_group").size().max()
)


# 13. Save final dataset
dataset.to_csv(
    OUTPUT_PATH,
    index=False,
    encoding="utf-8-sig",
    mode="x"
)

print("\n=== Saved ===")
print(OUTPUT_PATH)

print(
    "File size:",
    f"{OUTPUT_PATH.stat().st_size / 1024**2:.2f} MiB"
)

print("\n=== DATASET CREATION PASSED ===")