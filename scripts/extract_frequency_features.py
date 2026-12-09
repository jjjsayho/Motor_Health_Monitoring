import pandas as pd
from pathlib import Path

from src.data_loader import load_waveform
import numpy as np
from src.frequency_features import extract_frequency_features


# 1. Set paths
project_dir = Path(__file__).resolve().parents[1]

data_root = (
    project_dir.parent
    / "2020-02-125.기계시설물고장예지_sample"
)

inventory_path = (
    project_dir.parent
    / "Motor_Data_Validation"
    / "Motor_Data_Followup"
    / "motor_followup_results"
    / "motor_primary_current_2p2kw_local.csv"
)

output_path = project_dir / "local_data" / "frequency_features.csv"


# 2. Load inventory
df = pd.read_csv(inventory_path)

if len(df) != 1446 or not df["file_id"].is_unique:
    raise ValueError("Invalid inventory")

results = []
total = len(df)


# 3. Process all CSV files
for index, row in enumerate(df.itertuples(index=False), start=1):

    path = data_root / row.relative_path

    # Load waveform
    waveform = load_waveform(path)

    # Extract 11 time-domain features
    features = extract_frequency_features(waveform)

    # Add file information
    record = {
        "file_id": row.file_id,
        "equipment": row.equipment,
        "sensor": row.sensor,
        "label": row.label,
        "binary_label": row.binary_label,
        "estimated_session": row.estimated_session,
        "spec_variant": row.spec_variant
    }

    record.update(features)
    results.append(record)

    # Show progress
    if index % 100 == 0 or index == total:
        print(f"Processed: {index}/{total}")


# 4. Create feature DataFrame
feature_df = pd.DataFrame(results)

# Validate extracted frequency features
if feature_df.shape != (1446, 13):
    raise ValueError("Invalid feature table shape")

if not feature_df["file_id"].is_unique:
    raise ValueError("Duplicate file IDs")

feature_columns = [
    "dominant_freq",
    "psd_total_power",
    "band_60_power_ratio",
    "low_freq_power_ratio",
    "odd_harmonic_power_ratio",
    "high_freq_power_ratio"
]

if not np.isfinite(
    feature_df[feature_columns].to_numpy()
).all():
    raise ValueError("Invalid frequency features")

if not (feature_df["psd_total_power"] > 0).all():
    raise ValueError("Invalid PSD power")

ratio_columns = [
    col for col in feature_columns
    if col.endswith("_ratio")
]

ratios = feature_df[ratio_columns]

if not (
    (ratios >= -1e-10) &
    (ratios <= 100 + 1e-10)
).all().all():
    raise ValueError("Invalid power ratios")

print("Frequency feature validation: True")


# 5. Save results locally
feature_df.to_csv(output_path, index=False)


# 6. Print summary
print("\n===== Feature Extraction Summary =====")
print("Shape:", feature_df.shape)

print("\nLabel Counts:")
print(feature_df["label"].value_counts())

print("\nMissing Values:")
print(feature_df.isna().sum())

print("\nSaved:", output_path.name)