from pathlib import Path

import numpy as np
import pandas as pd

from src.feature_extractor import FEATURE_COLUMNS


OUTPUT_DIR = Path("local_data/full_2p2kw")
BATCH_DIR = OUTPUT_DIR / "feature_batches"

EXPECTED_TOTAL = 304045
BATCH_SIZE = 2000
EXPECTED_BATCHES = 153

KEY_COLUMNS = ["split", "path"]

RESULT_COLUMNS = [
    "split",
    "path",
    "status",
    "error_type",
    "error_message",
    *FEATURE_COLUMNS
]


# 1. Load expected file list
manifest = pd.read_csv(
    OUTPUT_DIR / "full_manifest.csv",
    usecols=[
        "split",
        "path",
        "is_representative"
    ]
)

expected = (
    manifest[manifest["is_representative"]]
    .sort_values(KEY_COLUMNS)
    .reset_index(drop=True)
)

assert len(expected) == EXPECTED_TOTAL


# 2. Check batch file names
batch_files = sorted(
    BATCH_DIR.glob("batch_*.csv")
)

expected_names = [
    f"batch_{i:03d}.csv"
    for i in range(1, EXPECTED_BATCHES + 1)
]

assert [
    p.name for p in batch_files
] == expected_names


# 3. Initialize validation counters
total_rows = 0
success_count = 0
failed_count = 0

nan_count = 0
infinite_count = 0

all_keys = []

feature_min = np.full(
    len(FEATURE_COLUMNS), np.inf
)

feature_max = np.full(
    len(FEATURE_COLUMNS), -np.inf
)


# 4. Validate each batch
for i, batch_path in enumerate(batch_files):

    batch = pd.read_csv(batch_path)

    assert list(batch.columns) == RESULT_COLUMNS

    start = i * BATCH_SIZE
    end = min(start + BATCH_SIZE, EXPECTED_TOTAL)

    expected_keys = expected.iloc[
        start:end
    ][KEY_COLUMNS].reset_index(drop=True)

    actual_keys = batch[
        KEY_COLUMNS
    ].reset_index(drop=True)

    assert actual_keys.equals(expected_keys), (
        f"File mismatch: {batch_path.name}"
    )

    assert batch["status"].isin([
        "success", "failed"
    ]).all()

    assert not batch.duplicated(
        KEY_COLUMNS
    ).any()

    success = batch[
        batch["status"].eq("success")
    ]

    failed = batch[
        batch["status"].eq("failed")
    ]

    values = success[
        FEATURE_COLUMNS
    ].to_numpy(dtype=np.float64)

    nan_count += np.isnan(values).sum()
    infinite_count += np.isinf(values).sum()

    if len(values):
        feature_min = np.minimum(
            feature_min,
            values.min(axis=0)
        )

        feature_max = np.maximum(
            feature_max,
            values.max(axis=0)
        )

    total_rows += len(batch)
    success_count += len(success)
    failed_count += len(failed)

    all_keys.append(actual_keys)

    if (i + 1) % 20 == 0 or i + 1 == EXPECTED_BATCHES:
        print(
            f"Validated: {i + 1}/{EXPECTED_BATCHES}",
            flush=True
        )


# 5. Check global uniqueness
keys = pd.concat(
    all_keys,
    ignore_index=True
)

duplicate_count = keys.duplicated(
    KEY_COLUMNS
).sum()


# 6. Print validation summary
print("\n=== Batch Validation Summary ===")

print("Batch files:", len(batch_files))
print("Total rows:", total_rows)
print("Successful rows:", success_count)
print("Failed rows:", failed_count)
print("Duplicate rows:", duplicate_count)
print("NaN values:", nan_count)
print("Infinite values:", infinite_count)
print("Features per file:", len(FEATURE_COLUMNS))
print("Total feature values:",
      success_count * len(FEATURE_COLUMNS))


# 7. Print feature ranges
print("\n=== Feature Ranges ===")

summary = pd.DataFrame({
    "feature": FEATURE_COLUMNS,
    "min": feature_min,
    "max": feature_max
})

print(summary.to_string(index=False))


# 8. Final validation
assert total_rows == EXPECTED_TOTAL
assert success_count == EXPECTED_TOTAL
assert failed_count == 0
assert duplicate_count == 0
assert nan_count == 0
assert infinite_count == 0

print("\n=== VALIDATION PASSED ===")