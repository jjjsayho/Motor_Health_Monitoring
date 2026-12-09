from pathlib import Path

import numpy as np
import pandas as pd

from src.feature_extractor import FEATURE_COLUMNS


DATA_DIR = Path("local_data/full_2p2kw")

KEY_COLUMNS = ["split", "path"]


# 1. Load saved learning dataset
dataset = pd.read_csv(
    DATA_DIR / "full_learning_dataset.csv"
)

print("=== Dataset Structure ===")

print("Rows:", len(dataset))
print("Columns:", len(dataset.columns))
print("Feature columns:", len(FEATURE_COLUMNS))

assert dataset.shape == (304045, 42)

assert set(FEATURE_COLUMNS).issubset(
    dataset.columns
)


# 2. Validate file and waveform uniqueness
assert not dataset.duplicated(
    KEY_COLUMNS
).any()

assert dataset["signal_hash"].is_unique

print("\n=== Uniqueness ===")
print("Duplicate file keys: 0")
print("Duplicate signal hashes: 0")


# 3. Validate missing and infinite values
values = dataset[
    FEATURE_COLUMNS
].to_numpy(dtype=np.float64)

assert np.isfinite(values).all()

assert not dataset.drop(
    columns=["train_group"]
).isna().any().any()

print("\n=== Numeric Validation ===")
print("NaN feature values:", np.isnan(values).sum())
print("Infinite feature values:", np.isinf(values).sum())


# 4. Compare with merged feature dataset
features = pd.read_csv(
    DATA_DIR / "full_features.csv"
)

assert dataset[KEY_COLUMNS].equals(
    features[KEY_COLUMNS]
)

assert np.allclose(
    values,
    features[FEATURE_COLUMNS].to_numpy(
        dtype=np.float64
    ),
    rtol=1e-12,
    atol=1e-12
)

print("Original extracted features preserved: True")


# 5. Validate binary labels
assert dataset["binary_label"].isin(
    [0, 1]
).all()

assert dataset["binary_label"].eq(
    dataset["label"].ne("normal").astype(int)
).all()

print("\n=== Label Validation ===")
print("Binary label consistency: True")


# 6. Validate main partitions
train = dataset[dataset["main_train"]]

val = dataset[dataset["main_val"]]

separate = dataset[dataset["separate_test"]]

partition_count = dataset[[
    "main_train",
    "main_val",
    "separate_test"
]].sum(axis=1)

assert partition_count.eq(1).all()

assert len(train) == 253492
assert len(val) == 29741
assert len(separate) == 20812

assert train["split"].eq("Training").all()
assert val["split"].eq("Validation").all()

assert not train["sample_signal_match"].any()


# 7. Validate waveform leakage
train_hashes = set(train["signal_hash"])
val_hashes = set(val["signal_hash"])
separate_hashes = set(separate["signal_hash"])

assert not train_hashes & val_hashes
assert not train_hashes & separate_hashes
assert not val_hashes & separate_hashes

print("\n=== Leakage Validation ===")

print("Train / Validation overlap: 0")
print("Train / Separate overlap: 0")
print("Validation / Separate overlap: 0")
print("Old sample overlap in training: 0")


# 8. Validate supplementary evaluation masks
assert dataset["main_val_no_common"].eq(
    dataset["main_val"]
    & ~dataset["hash_common_session"]
).all()

assert dataset["main_val_no_sample"].eq(
    dataset["main_val"]
    & ~dataset["sample_signal_match"]
).all()

assert dataset["main_val_no_common_no_sample"].eq(
    dataset["main_val_no_common"]
    & dataset["main_val_no_sample"]
).all()

assert dataset["main_val_no_common"].sum() == 24012
assert dataset["main_val_no_sample"].sum() == 28490

assert dataset[
    "main_val_no_common_no_sample"
].sum() == 22972

print("Supplementary evaluation masks: Valid")


# 9. Validate training groups
assert train["train_group"].notna().all()

assert dataset.loc[
    ~dataset["main_train"],
    "train_group"
].isna().all()

assert train["train_group"].nunique() == 10904

assert train.groupby(
    "estimated_session"
)["train_group"].nunique().eq(1).all()

print("\n=== Training Group Validation ===")

print(
    "Training sessions:",
    train["estimated_session"].nunique()
)

print(
    "Training groups:",
    train["train_group"].nunique()
)

print(
    "Missing training groups:",
    train["train_group"].isna().sum()
)

print(
    "Intentional empty groups:",
    dataset["train_group"].isna().sum()
)


# 10. Final summary
print("\n=== FINAL DATASET VALIDATION PASSED ===")

print("Dataset ready for machine learning.")