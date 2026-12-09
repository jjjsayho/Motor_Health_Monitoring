from pathlib import Path

import numpy as np
import pandas as pd

from src.feature_extractor import FEATURE_COLUMNS


OUTPUT_DIR = Path("local_data/full_2p2kw")
BATCH_DIR = OUTPUT_DIR / "feature_batches"

OUTPUT_PATH = OUTPUT_DIR / "full_features.csv"

EXPECTED_ROWS = 304045
EXPECTED_BATCHES = 153

KEY_COLUMNS = ["split", "path"]

OUTPUT_COLUMNS = [
    *KEY_COLUMNS,
    *FEATURE_COLUMNS
]


# 1. Load batch file list
batch_files = sorted(
    BATCH_DIR.glob("batch_*.csv")
)

assert [p.name for p in batch_files] == [
    f"batch_{i:03d}.csv"
    for i in range(1, EXPECTED_BATCHES + 1)
]


# 2. Load each batch
frames = []

for i, path in enumerate(batch_files, start=1):

    batch = pd.read_csv(path)

    assert batch["status"].eq("success").all()

    frames.append(
        batch[OUTPUT_COLUMNS].copy()
    )

    if i % 20 == 0 or i == EXPECTED_BATCHES:
        print(
            f"Loaded: {i}/{EXPECTED_BATCHES}",
            flush=True
        )


# 3. Merge all batches
features = pd.concat(
    frames,
    ignore_index=True
)

del frames


# 4. Validate merged dataset
assert len(features) == EXPECTED_ROWS

assert list(features.columns) == OUTPUT_COLUMNS

assert not features.duplicated(
    KEY_COLUMNS
).any()

assert np.isfinite(
    features[FEATURE_COLUMNS].to_numpy(
        dtype=np.float64
    )
).all()


# 5. Compare with manifest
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

assert features[KEY_COLUMNS].equals(
    expected[KEY_COLUMNS]
)


# 6. Print merged dataset summary
print("\n=== Merged Feature Dataset ===")

print("Rows:", len(features))
print("Columns:", len(features.columns))
print("Feature columns:", len(FEATURE_COLUMNS))

print("\n=== Rows by Split ===")
print(features.groupby("split").size())

print("\nDuplicate rows:",
      features.duplicated(KEY_COLUMNS).sum())

print("NaN values:",
      features[FEATURE_COLUMNS].isna().sum().sum())


# 7. Save merged feature dataset
features.to_csv(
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