import os
import json
import time
import math
import hashlib
import argparse
from pathlib import Path

import pandas as pd

from src.feature_extractor import (
    FEATURE_COLUMNS,
    extract_all_features
)


DATA_ROOT = Path(
    os.environ["MOTOR_DATA_ROOT"]
).resolve()

OUTPUT_DIR = Path("local_data/full_2p2kw")

MANIFEST_PATH = OUTPUT_DIR / "full_manifest.csv"
BATCH_DIR = OUTPUT_DIR / "feature_batches"

BATCH_SIZE = 2000

RESULT_COLUMNS = [
    "split",
    "path",
    "status",
    "error_type",
    "error_message",
    *FEATURE_COLUMNS
]


# 1. Calculate file fingerprint
def file_hash(path):

    with path.open("rb") as f:
        return hashlib.file_digest(
            f, "sha256"
        ).hexdigest()


# 2. Resolve original CSV path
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


# 3. Extract features from one file
def process_file(row):

    result = {
        "split": row.split,
        "path": row.path,
        "status": "success",
        "error_type": "",
        "error_message": ""
    }

    try:

        csv_path = resolve_csv_path(
            row.split,
            row.path
        )

        features = extract_all_features(csv_path)

        result.update(features)

    except Exception as e:

        result["status"] = "failed"
        result["error_type"] = type(e).__name__
        result["error_message"] = str(e)

    return result


def main():

    # 4. Parse execution options
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--max-batches",
        type=int,
        default=None
    )

    args = parser.parse_args()

    if args.max_batches is not None:
        if args.max_batches < 1:
            parser.error(
                "--max-batches must be positive"
            )


    # 5. Load retained files
    df = pd.read_csv(
        MANIFEST_PATH,
        usecols=[
            "split",
            "path",
            "is_representative"
        ],
        dtype={
            "split": str,
            "path": str
        }
    )

    kept = (
        df[df["is_representative"]]
        .sort_values(["split", "path"])
        .reset_index(drop=True)
    )

    assert len(kept) == 304045
    assert not kept.duplicated(
        ["split", "path"]
    ).any()

    total_batches = math.ceil(
        len(kept) / BATCH_SIZE
    )

    BATCH_DIR.mkdir(
        parents=True,
        exist_ok=True
    )


    # 6. Check extraction configuration
    source_files = [
        Path(__file__),
        Path("src/data_loader.py"),
        Path("src/time_features.py"),
        Path("src/frequency_features.py"),
        Path("src/feature_extractor.py")
    ]

    config = {
        "data_root": str(DATA_ROOT),
        "manifest_sha256": file_hash(MANIFEST_PATH),
        "total_files": len(kept),
        "batch_size": BATCH_SIZE,
        "feature_columns": FEATURE_COLUMNS,
        "source_hashes": {
            str(path): file_hash(path)
            for path in source_files
        }
    }

    config_path = BATCH_DIR / "run_config.json"

    if config_path.exists():

        with config_path.open(
            encoding="utf-8"
        ) as f:
            saved_config = json.load(f)

        if saved_config != config:
            raise RuntimeError(
                "Extraction configuration changed"
            )

    else:

        if list(BATCH_DIR.glob("batch_*.csv")):
            raise RuntimeError(
                "Existing batches without configuration"
            )

        with config_path.open(
            "x", encoding="utf-8"
        ) as f:
            json.dump(config, f, indent=2)


    # 7. Initialize counters
    completed = 0
    success_count = 0
    failed_count = 0
    new_batches = 0
    start_time = time.perf_counter()

    print("=== Extraction Configuration ===")
    print("Total files:", len(kept))
    print("Batch size:", BATCH_SIZE)
    print("Total batches:", total_batches)

    print("\n=== Batch Processing ===")


    # 8. Process each batch
    for batch_idx in range(total_batches):

        start_idx = batch_idx * BATCH_SIZE

        end_idx = min(
            start_idx + BATCH_SIZE,
            len(kept)
        )

        batch = kept.iloc[start_idx:end_idx]

        output = BATCH_DIR / (
            f"batch_{batch_idx + 1:03d}.csv"
        )


        # 9. Skip validated completed batches
        if output.exists():

            saved = pd.read_csv(
                output,
                dtype={"split": str, "path": str}
            )

            expected_keys = batch[
                ["split", "path"]
            ].reset_index(drop=True)

            actual_keys = saved[
                ["split", "path"]
            ].reset_index(drop=True)

            assert actual_keys.equals(expected_keys)
            assert list(saved.columns) == RESULT_COLUMNS

            assert saved["status"].isin([
                "success", "failed"
            ]).all()

            completed += len(saved)
            success_count += saved["status"].eq(
                "success"
            ).sum()

            failed_count += saved["status"].eq(
                "failed"
            ).sum()

            print(f"Batch {batch_idx + 1:03d}: skipped")

            continue


        # 10. Limit newly processed batches
        if (
            args.max_batches is not None
            and new_batches >= args.max_batches
        ):
            break


        # 11. Extract features
        batch_start = time.perf_counter()

        records = [
            process_file(row)
            for row in batch.itertuples(index=False)
        ]

        result = pd.DataFrame(
            records,
            columns=RESULT_COLUMNS
        )

        success = result["status"].eq(
            "success"
        ).sum()

        failed = result["status"].eq(
            "failed"
        ).sum()


        # 12. Save completed batch safely
        temp_path = output.with_suffix(".tmp")

        result.to_csv(
            temp_path,
            index=False,
            encoding="utf-8-sig"
        )

        temp_path.replace(output)


        # 13. Update processing progress
        completed += len(result)
        success_count += success
        failed_count += failed
        new_batches += 1

        elapsed = (
            time.perf_counter() - batch_start
        )

        progress = completed / len(kept) * 100

        print(
            f"Batch {batch_idx + 1:03d}"
            f"/{total_batches:03d} | "
            f"Success: {success} | "
            f"Failed: {failed} | "
            f"Time: {elapsed:.2f}s | "
            f"Progress: {progress:.2f}%",
            flush=True
        )


    # 14. Print execution summary
    elapsed = time.perf_counter() - start_time

    print("\n=== Execution Summary ===")
    print("Completed files:", completed)
    print("Successful files:", success_count)
    print("Failed files:", failed_count)
    print("New batches:", new_batches)
    print("Remaining files:", len(kept) - completed)
    print(f"Elapsed: {elapsed:.2f} seconds")
    print("Output directory:", BATCH_DIR)


if __name__ == "__main__":
    main()