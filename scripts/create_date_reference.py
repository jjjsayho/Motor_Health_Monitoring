import json
import pandas as pd
from pathlib import Path

# 1. Set paths
project_dir = Path(__file__).resolve().parents[1]

validation_dir = project_dir.parent / "Motor_Data_Validation"

detail_path = validation_dir / "motor_local_detail.json"

inventory_path = (
    validation_dir
    / "Motor_Data_Followup"
    / "motor_followup_results"
    / "motor_primary_current_2p2kw_local.csv"
)

# 2. Load existing validation records
with open(detail_path, encoding="utf-8-sig") as f:
    data = json.load(f)

records = []

for row in data["file_records"]:
    records.append({
        "relative_path": row["relative_path"],
        "timestamp": row["timestamp_used_for_estimation"],
        "timestamp_source": row["timestamp_source"],
        "original_timestamp": row["timestamps"]["original_filename"],
        "detail_session": row["estimated_session"]
    })

detail_df = pd.DataFrame(records)

# 3. Load primary inventory
inventory = pd.read_csv(
    inventory_path,
    dtype={"file_id": str}
)

# 4. Match existing validation records
merged = inventory.merge(
    detail_df,
    on="relative_path",
    how="left",
    validate="one_to_one"
)

if len(merged) != 1446:
    raise ValueError("Invalid row count")

if merged["timestamp"].isna().any():
    raise ValueError("Missing timestamp")

if not merged["file_id"].is_unique:
    raise ValueError("Duplicate file ID")

if merged["estimated_session"].isna().any():
    raise ValueError("Missing session")

if not merged["estimated_session"].equals(
    merged["detail_session"]
):
    raise ValueError("Session mismatch")

# 5. Extract measurement date
timestamp = pd.to_datetime(
    merged["timestamp"],
    format="mixed",
    errors="raise"
)

original_timestamp = pd.to_datetime(
    merged["original_timestamp"],
    format="mixed",
    errors="raise"
)

if timestamp.isna().any() or original_timestamp.isna().any():
    raise ValueError("Invalid timestamp")

if not timestamp.eq(original_timestamp).all():
    raise ValueError("Timestamp source mismatch")

merged["measurement_date"] = timestamp.dt.strftime(
    "%Y-%m-%d"
)

# 6. Create date reference table
date_df = merged[[
    "file_id",
    "equipment",
    "label",
    "estimated_session",
    "measurement_date"
]].copy()

# 7. Validate date counts
print("===== Date Reference Validation =====")

print("Shape:", date_df.shape)
print("Unique dates:", date_df["measurement_date"].nunique())
print("Unique sessions:", date_df["estimated_session"].nunique())
print("Missing values:", date_df.isna().sum().sum())

print("\nTimestamp source counts:")
print(merged["timestamp_source"].value_counts())

print("\n===== Dates by Equipment =====")
print(
    date_df.groupby("equipment")["measurement_date"]
    .nunique()
)

print("\n===== Dates by Equipment and Label =====")
print(
    date_df.groupby(
        ["equipment", "label"]
    )["measurement_date"].nunique()
)

# 8. Save locally
output_path = (
    project_dir / "local_data" / "measurement_dates.csv"
)

date_df.to_csv(output_path, index=False)

print("\nSaved:", output_path.name)