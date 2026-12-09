import pandas as pd
import numpy as np
from pathlib import Path

# 1. Load combined features
project_dir = Path(__file__).resolve().parents[1]
data_dir = project_dir / "local_data"

df = pd.read_csv(
    data_dir / "combined_features.csv",
    dtype={"file_id": str}
)

# 2. Validate dataset
equipment_list = ["A001", "A002", "A003", "A004"]

if len(df) != 1446:
    raise ValueError("Invalid dataset size")

if df["file_id"].isna().any() or not df["file_id"].is_unique:
    raise ValueError("Invalid file IDs")

if set(df["equipment"]) != set(equipment_list):
    raise ValueError("Invalid equipment groups")

# 3. Create four evaluation folds
folds = []

for fold, test_equipment in enumerate(equipment_list, start=1):

    split = df[
        ["file_id", "equipment", "binary_label"]
    ].copy()

    split["fold"] = fold

    split["split"] = np.where(
        split["equipment"] == test_equipment,
        "test",
        "train"
    )

    # 4. Validate separation
    train = split[split["split"] == "train"]
    test = split[split["split"] == "test"]

    if set(train["equipment"]) & set(test["equipment"]):
        raise ValueError("Equipment leakage")

    if set(train["binary_label"]) != {0, 1}:
        raise ValueError("Missing training label")

    if set(test["binary_label"]) != {0, 1}:
        raise ValueError("Missing test label")

    folds.append(split)

    print(f"\n===== Fold {fold} =====")
    print("Test equipment:", test_equipment)
    print("Train files:", len(train))
    print("Test files:", len(test))
    print("Equipment overlap: False")
    print("Both labels present: True")

# 5. Combine fold assignments
fold_df = pd.concat(folds, ignore_index=True)

if len(fold_df) != 1446 * 4:
    raise ValueError("Invalid fold table size")

if fold_df.duplicated(["fold", "file_id"]).any():
    raise ValueError("Duplicate fold assignment")

test_counts = (
    fold_df[fold_df["split"] == "test"]
    .groupby("file_id")
    .size()
)

if len(test_counts) != 1446 or not test_counts.eq(1).all():
    raise ValueError("Invalid test assignment")

# 6. Save frozen fold assignments
output_path = data_dir / "evaluation_folds.csv"

if output_path.exists():
    existing = pd.read_csv(
        output_path,
        dtype={"file_id": str}
    )

    if not existing.equals(fold_df):
        raise ValueError("Frozen fold assignments changed")
else:
    fold_df.to_csv(output_path, index=False)

print("\n===== Fold Summary =====")
print("Shape:", fold_df.shape)
print("Number of folds:", fold_df["fold"].nunique())
print("Each file tested once: True")
print("Saved:", output_path.name)