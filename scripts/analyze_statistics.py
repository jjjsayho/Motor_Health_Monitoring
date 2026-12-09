import pandas as pd
from pathlib import Path

# 1. Load feature dataset
project_dir = Path(__file__).resolve().parents[1]

df = pd.read_csv(
    project_dir / "local_data" / "combined_features.csv"
)

# 2. Select features for exploratory analysis
features = [
    "mean_rms",
    "rms_deviation",
    "band_60_power_ratio",
    "low_freq_power_ratio",
    "odd_harmonic_power_ratio",
    "high_freq_power_ratio"
]

# 3. File-level statistics
file_stats = (
    df.groupby(["equipment", "label"])[features]
    .agg(["count", "mean", "std", "median", "min", "max"])
)

# 4. Calculate session-level representative values
session_df = (
    df.groupby(
        ["equipment", "label", "estimated_session"]
    )[features]
    .median()
    .reset_index()
)

# 5. Session-level statistics
session_stats = (
    session_df.groupby(["equipment", "label"])[features]
    .agg(["count", "mean", "std", "median", "min", "max"])
)

# 6. Save results
output_dir = project_dir / "results" / "tables"
output_dir.mkdir(parents=True, exist_ok=True)

file_stats.to_csv(
    output_dir / "file_statistics.csv"
)

session_stats.to_csv(
    output_dir / "session_statistics.csv"
)

session_df.to_csv(
    project_dir / "local_data" / "session_features.csv",
    index=False
)

# 7. Print summary
print("===== File Counts =====")
print(df.groupby(["equipment", "label"]).size())

print("\n===== Session Counts =====")
print(session_df.groupby(["equipment", "label"]).size())

print("\nUnique sessions:",
      df["estimated_session"].nunique())

print("Label-specific session rows:", len(session_df))

print("\n===== File-level Median =====")
print(
    df.groupby(["equipment", "label"])[features]
    .median()
    .round(4)
    .to_string()
)

print("\n===== Session-level Median =====")
print(
    session_df.groupby(["equipment", "label"])[features]
    .median()
    .round(4)
    .to_string()
)