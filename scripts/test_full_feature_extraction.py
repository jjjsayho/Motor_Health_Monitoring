import os
import time
from pathlib import Path
from collections import Counter

import numpy as np
import pandas as pd

from src.feature_extractor import (
    FEATURE_COLUMNS,
    extract_all_features
)


DATA_ROOT = Path(
    os.environ["MOTOR_DATA_ROOT"]
).resolve()

MANIFEST_PATH = Path(
    "local_data/full_2p2kw/full_manifest.csv"
)

SAMPLES_PER_GROUP = 5
RANDOM_SEED = 42


# 1. Load retained data
df = pd.read_csv(MANIFEST_PATH)

kept = df[df["is_representative"]].copy()

assert len(kept) == 304045


# 2. Select samples from each equipment-label group
samples = (
    kept.sample(frac=1, random_state=RANDOM_SEED)
    .groupby([
        "equipment",
        "sensor",
        "split",
        "label"
    ])
    .head(SAMPLES_PER_GROUP)
    .reset_index(drop=True)
)


# 3. Resolve original CSV path
def resolve_csv_path(split, relative_path):

    candidates = [
        DATA_ROOT / relative_path,

        DATA_ROOT / split / relative_path,

        DATA_ROOT / split / "current"
        / relative_path,

        DATA_ROOT / split / "current"
        / "2.2kW" / relative_path
    ]

    matches = {
        p.resolve()
        for p in candidates
        if p.is_file()
        and p.resolve().is_relative_to(DATA_ROOT)
    }

    if len(matches) != 1:
        raise ValueError("CSV path resolution failed")

    return matches.pop()


# 4. Test feature extraction
results = []
errors = Counter()
processing_times = []

print("=== Test Configuration ===")
print("Total retained files:", len(kept))
print("Test files:", len(samples))
print("Features per file:", len(FEATURE_COLUMNS))

total_start = time.perf_counter()

for i, row in enumerate(
    samples.itertuples(index=False), start=1
):

    start = time.perf_counter()

    try:
        csv_path = resolve_csv_path(
            row.split, row.path
        )

        features = extract_all_features(csv_path)

        assert list(features) == FEATURE_COLUMNS
        assert len(features) == 17

        results.append(features)

        processing_times.append(
            time.perf_counter() - start
        )

    except Exception as e:
        errors[type(e).__name__] += 1

    if i % 20 == 0 or i == len(samples):
        print(f"Processed: {i}/{len(samples)}")


elapsed = time.perf_counter() - total_start


# 5. Print success and failure counts
print("\n=== Extraction Results ===")

print("Success:", len(results))
print("Failed:", sum(errors.values()))

print(
    "Success rate:",
    f"{len(results) / len(samples) * 100:.2f}%"
)

print("Errors:", dict(errors))


# 6. Validate extracted feature values
if results:

    features_df = pd.DataFrame(
        results,
        columns=FEATURE_COLUMNS
    )

    print("\n=== Feature Validation ===")
    print("Shape:", features_df.shape)

    print(
        "NaN count:",
        features_df.isna().sum().sum()
    )

    print(
        "Infinite count:",
        np.isinf(features_df.to_numpy()).sum()
    )

    print("\n=== Feature Statistics ===")

    print(
        features_df.describe()
        .loc[["min", "mean", "max"]]
        .T.to_string()
    )


# 7. Estimate processing time
print("\n=== Performance ===")

print(f"Total elapsed: {elapsed:.3f} sec")

if processing_times:

    mean_time = np.mean(processing_times)

    print(
        f"Mean time per file: "
        f"{mean_time * 1000:.3f} ms"
    )

    print(
        f"Median time per file: "
        f"{np.median(processing_times) * 1000:.3f} ms"
    )

    print(
        f"95th percentile: "
        f"{np.percentile(processing_times, 95) * 1000:.3f} ms"
    )

    print(
        f"Files per second: "
        f"{1 / mean_time:.2f}"
    )

    estimated_hours = (
        len(kept) * mean_time / 3600
    )

    print(
        f"Estimated full extraction: "
        f"{estimated_hours:.2f} hours"
    )