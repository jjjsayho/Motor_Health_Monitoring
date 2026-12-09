import pandas as pd
import numpy as np
from pathlib import Path

# 1. Set paths
project_dir = Path(__file__).resolve().parents[1]
data_dir = project_dir / "local_data"

time_df = pd.read_csv(data_dir / "time_features.csv")
freq_df = pd.read_csv(data_dir / "frequency_features.csv")

# 2. Validate file IDs
for df in [time_df, freq_df]:
    if len(df) != 1446:
        raise ValueError("Invalid number of files")

    if df["file_id"].isna().any():
        raise ValueError("Missing file ID")

    if not df["file_id"].is_unique:
        raise ValueError("Duplicate file IDs")

# 3. Check missing or different file IDs
if set(time_df["file_id"]) != set(freq_df["file_id"]):
    raise ValueError("File ID mismatch")

print("File ID validation: True")

# 4. Align rows by file ID
time_df = time_df.set_index("file_id").sort_index()
freq_df = freq_df.set_index("file_id").sort_index()

# 5. Validate metadata consistency
metadata_columns = [
    "equipment",
    "sensor",
    "label",
    "binary_label",
    "estimated_session",
    "spec_variant"
]

for col in metadata_columns:
    if time_df[col].isna().any() or freq_df[col].isna().any():
        raise ValueError(f"Missing metadata: {col}")

    if not time_df[col].equals(freq_df[col]):
        raise ValueError(f"Metadata mismatch: {col}")

print("Metadata validation: True")

# 6. Remove duplicate metadata from frequency table
freq_only = freq_df.drop(columns=metadata_columns)

# 7. One-to-one merge
combined = pd.merge(
    time_df,
    freq_only,
    left_index=True,
    right_index=True,
    how="inner",
    validate="one_to_one"
).reset_index()

# 8. Validate final table
if combined.shape != (1446, 24):
    raise ValueError("Invalid combined table shape")

if combined.isna().any().any():
    raise ValueError("Missing values in combined table")

feature_columns = [
    col for col in combined.columns
    if col not in ["file_id"] + metadata_columns
]

if len(feature_columns) != 17:
    raise ValueError("Invalid feature count")

if not np.isfinite(
    combined[feature_columns].to_numpy()
).all():
    raise ValueError("Invalid feature values")

# 9. Save combined features locally
output_path = data_dir / "combined_features.csv"
combined.to_csv(output_path, index=False)

# 10. Print summary
print("\n===== Combined Feature Summary =====")
print("Shape:", combined.shape)
print("Number of features:", len(feature_columns))
print("Unique file IDs:", combined["file_id"].is_unique)
print("Missing values:", combined.isna().sum().sum())

print("\nLabel Counts:")
print(combined["label"].value_counts())

print("\nSaved:", output_path.name)