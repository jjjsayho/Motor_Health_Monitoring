import argparse
import hashlib
import json
import platform
import sys

from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
import joblib

from src.feature_extractor import FEATURE_COLUMNS

from src.model_metrics import self_test as metrics_self_test

from src.model_inference import (
    predict_lr,
    predict_rms,
)

from src.model_evaluation import (
    MODEL_PATHS,
    MODEL_NAMES,
    EXPECTED_THRESHOLDS,
    load_evaluation_models,
    predict_all_models,
    evaluate_predictions,
    evaluate_all_models,
    benchmark_inference,
    get_model_sizes,
)


# 1. Paths and evaluation configuration

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATA_PATH = (
    PROJECT_ROOT / "local_data" / "full_2p2kw"
    / "full_learning_dataset.csv"
)

RESULT_DIR = (
    PROJECT_ROOT / "results" / "formal_evaluation"
)

EXPECTED_SUPPORT = {
    "main_train": (253492, 190772, 62720),
    "main_val": (29741, 21805, 7936),
    "main_val_no_common": (24012, 18413, 5599),
    "main_val_no_sample": (28490, 21280, 7210),
    "main_val_no_common_no_sample": (22972, 17915, 5057),
    "separate_test": (20812, 252, 20560),
    "s001_training": (18274, 0, 18274),
    "s001_validation": (2538, 252, 2286),
    "s001_validation_no_sample": (2057, 0, 2057),
}

FLAG_COLUMNS = [
    "main_train",
    "main_val",
    "main_val_no_common",
    "main_val_no_sample",
    "main_val_no_common_no_sample",
    "separate_test",
    "sample_signal_match",
    "hash_common_session",
]

METADATA_COLUMNS = [
    "split",
    "equipment",
    "sensor",
    "label",
    "binary_label",
    "estimated_session",
    "signal_hash",
] + FLAG_COLUMNS

OUTPUT_FILES = {
    "main": [
        "main_metrics.csv",
        "inference_benchmark.csv",
        "model_sizes.csv",
        "main_evaluation.json",
    ],
    "supplementary": [
        "supplementary_metrics.csv",
        "supplementary_evaluation.json",
    ],
    "breakdown": [
        "equipment_metrics.csv",
        "fault_type_metrics.csv",
        "breakdown_evaluation.json",
    ],
    "separate": [
        "separate_metrics.csv",
        "separate_evaluation.json",
    ],
}


# 2. File fingerprints

def file_sha256(path):
    digest = hashlib.sha256()

    with open(path, "rb") as f:
        for block in iter(
            lambda: f.read(1024 * 1024), b""
        ):
            digest.update(block)

    return digest.hexdigest()


def get_fixed_file_hashes():
    paths = {
        "dataset": DATA_PATH,
        **MODEL_PATHS,
    }

    return {
        key: file_sha256(path)
        for key, path in paths.items()
    }


# 3. Load and validate the existing dataset

def validate_support(name, frame):
    actual = (
        len(frame),
        int(frame["binary_label"].eq(0).sum()),
        int(frame["binary_label"].eq(1).sum()),
    )

    expected = EXPECTED_SUPPORT[name]

    if actual != expected:
        raise ValueError(
            f"{name}: support mismatch "
            f"{actual} != {expected}"
        )


def load_dataset():
    columns = (
        list(FEATURE_COLUMNS)
        + METADATA_COLUMNS
    )

    df = pd.read_csv(
        DATA_PATH,
        usecols=columns,
        low_memory=False,
    )

    if len(df) != 304045:
        raise ValueError("Invalid dataset size")

    for flag in FLAG_COLUMNS:
        if df[flag].dtype != bool:
            raise ValueError(f"Invalid flag dtype: {flag}")

        if df[flag].isna().any():
            raise ValueError(f"Missing flag: {flag}")

    if not df["binary_label"].isin([0, 1]).all():
        raise ValueError("Invalid binary labels")

    if df["label"].isna().any():
        raise ValueError("Missing original labels")

    expected_labels = df["label"].ne("normal").astype(int)

    if not df["binary_label"].eq(expected_labels).all():
        raise ValueError("Binary label mismatch")

    if df["signal_hash"].isna().any():
        raise ValueError("Missing signal hashes")

    if df["signal_hash"].duplicated().any():
        raise ValueError("Duplicate signal hashes")

    partition = df[
        ["main_train", "main_val", "separate_test"]
    ].sum(axis=1)

    if not partition.eq(1).all():
        raise ValueError("Invalid dataset partition")

    train = df["main_train"]
    val = df["main_val"]
    separate = df["separate_test"]

    official_train = df["split"].eq("Training")
    official_val = df["split"].eq("Validation")

    if not (official_train | official_val).all():
        raise ValueError("Unknown official split")

    if not train.eq(~separate & official_train).all():
        raise ValueError("Training split mismatch")

    if not val.eq(~separate & official_val).all():
        raise ValueError("Validation split mismatch")

    if (train & df["sample_signal_match"]).any():
        raise ValueError("Sample overlap in training")

    expected_flags = {
        "main_val_no_common":
            val & ~df["hash_common_session"],

        "main_val_no_sample":
            val & ~df["sample_signal_match"],

        "main_val_no_common_no_sample":
            val & ~df["hash_common_session"]
                & ~df["sample_signal_match"],
    }

    for flag, expected in expected_flags.items():
        if not df[flag].eq(expected).all():
            raise ValueError(f"Flag mismatch: {flag}")

    if df[METADATA_COLUMNS].isna().any().any():
        raise ValueError("Missing evaluation metadata")

    return df


# 4. Select existing evaluation subsets

def select_dataset(df, name):
    if name in FLAG_COLUMNS:
        mask = df[name]

    elif name == "s001_training":
        mask = (
            df["separate_test"]
            & df["split"].eq("Training")
        )

    elif name == "s001_validation":
        mask = (
            df["separate_test"]
            & df["split"].eq("Validation")
        )

    elif name == "s001_validation_no_sample":
        mask = (
            df["separate_test"]
            & df["split"].eq("Validation")
            & ~df["sample_signal_match"]
        )

    else:
        raise ValueError(f"Unknown dataset: {name}")

    frame = df.loc[mask].reset_index(drop=True)

    validate_support(name, frame)

    if frame["main_train"].any():
        raise ValueError("Training data selected for evaluation")

    return frame


# 5. Create and display evaluation records

def make_records(
    dataset_name,
    metrics_by_model,
    extra=None,
):
    records = []

    for key, metrics in metrics_by_model.items():
        record = {
            "dataset": dataset_name,
            "model_key": key,
            "model": MODEL_NAMES[key],
            "threshold": EXPECTED_THRESHOLDS[key],
            **(extra or {}),
            **metrics,
        }

        records.append(record)

    return records


def format_percent(value):
    if value is None:
        return "N/A"

    return f"{100 * value:.4f}%"


def print_records(records):
    for row in records:
        print(
            f"\n[{row['dataset']}] "
            f"{row['model']}"
        )

        print(
            f"Files={row['n_samples']:,} | "
            f"Normal={row['normal_support']:,} | "
            f"Fault={row['fault_support']:,}"
        )

        print(
            f"Sessions={row['session_support']:,} | "
            f"Normal sessions={row['normal_session_support']:,} | "
            f"Fault sessions={row['fault_session_support']:,}"
        )

        for key in [
            "accuracy",
            "balanced_accuracy",
            "precision",
            "fault_recall",
            "false_negative_rate",
            "specificity",
            "false_positive_rate",
            "macro_f1",
            "roc_auc",
            "average_precision",
        ]:
            print(
                f"{key:22s}: "
                f"{format_percent(row[key])}"
            )

        print(
            f"TN={row['tn']:,} "
            f"FP={row['fp']:,} "
            f"FN={row['fn']:,} "
            f"TP={row['tp']:,}"
        )


# 6. Evaluate a complete dataset

def evaluate_dataset(df, name, models):
    frame = select_dataset(df, name)

    outputs = predict_all_models(frame, models)

    metrics = evaluate_all_models(
        frame, outputs
    )

    records = make_records(name, metrics)

    return frame, outputs, records


# 7. Evaluate subsets of existing batch outputs

def evaluate_group(
    frame,
    outputs,
    indices,
    dataset_name,
    extra=None,
):
    indices = np.asarray(indices, dtype=int)

    subset = frame.iloc[indices].reset_index(
        drop=True
    )

    subset_outputs = {
        key: {
            "scores": output["scores"][indices],
            "predictions": output["predictions"][indices],
        }
        for key, output in outputs.items()
    }

    metrics = evaluate_all_models(
        subset, subset_outputs
    )

    return make_records(
        dataset_name,
        metrics,
        extra,
    )


# 8. Evaluate equipment and fault types

def evaluate_breakdown(df, models):
    frame = select_dataset(df, "main_val")

    outputs = predict_all_models(frame, models)

    equipment_records = []
    fault_records = []

    groups = frame.groupby(
        ["equipment", "sensor"],
        sort=True,
    ).indices

    if len(groups) != 8:
        raise ValueError(
            f"Expected 8 equipment cohorts, got {len(groups)}"
        )

    equipment_total = 0

    for number, (_, indices) in enumerate(
        groups.items(), 1
    ):
        alias = f"E{number:02d}"

        subset = frame.iloc[indices]

        fault_types = sorted(
            subset.loc[
                subset["binary_label"].eq(1),
                "label"
            ].unique().tolist()
        )

        records = evaluate_group(
            frame,
            outputs,
            indices,
            alias,
            {
                "equipment_alias": alias,
                "fault_types": (
                    ", ".join(fault_types)
                    if fault_types else "normal_only"
                ),
            },
        )

        equipment_records.extend(records)

        equipment_total += len(indices)

    if equipment_total != len(frame):
        raise ValueError("Equipment support mismatch")

    fault_frame = frame.loc[
        frame["binary_label"].eq(1)
    ]

    labels = sorted(
        fault_frame["label"].unique().tolist()
    )

    if set(labels) != {
        "misalignment",
        "bearing",
        "loose_belt",
    }:
        raise ValueError(
            f"Unexpected fault types: {labels}"
        )

    fault_total = 0

    for label in labels:
        mask = (
            frame["binary_label"].eq(1)
            & frame["label"].eq(label)
        )

        indices = np.flatnonzero(
            mask.to_numpy()
        )

        records = evaluate_group(
            frame,
            outputs,
            indices,
            label,
            {"fault_type": label},
        )

        fault_records.extend(records)

        fault_total += len(indices)

    if fault_total != 7936:
        raise ValueError("Fault-type support mismatch")

    return equipment_records, fault_records


# 9. Synthetic self-test without official evaluation data

def run_self_test():
    print("=== EXISTING METRICS SELF-TEST ===")
    metrics_self_test()

    print("\n=== LOAD FIXED MODELS ===")

    models = load_evaluation_models()

    pipeline = models["lr_ba"]["pipeline"]

    scaler = pipeline.steps[0][1]
    lr = pipeline.steps[1][1]

    targets = np.array([
        0.30, 0.55, 0.80,
        0.30, 0.55, 0.80,
    ])

    X = np.tile(
        scaler.mean_, (len(targets), 1)
    )

    rms_index = list(FEATURE_COLUMNS).index(
        "mean_rms"
    )

    threshold = EXPECTED_THRESHOLDS["rms"]

    X[:, rms_index] = [
        threshold - 0.1,
        threshold,
        threshold + 0.1,
        threshold - 0.1,
        threshold,
        threshold + 0.1,
    ]

    weights = lr.coef_[0]

    candidates = np.array([
        i for i in range(len(weights))
        if i != rms_index
    ])

    j = candidates[
        np.argmax(np.abs(weights[candidates]))
    ]

    if weights[j] == 0:
        raise ValueError(
            "Cannot construct synthetic LR inputs"
        )

    current_z = (
        (X - scaler.mean_) / scaler.scale_
    ) @ weights + lr.intercept_[0]

    target_z = np.log(
        targets / (1 - targets)
    )

    X[:, j] += (
        (target_z - current_z)
        * scaler.scale_[j] / weights[j]
    )

    frame = pd.DataFrame(
        X,
        columns=FEATURE_COLUMNS,
    )

    frame["binary_label"] = [0, 0, 0, 1, 1, 1]
    frame["equipment"] = "synthetic"
    frame["sensor"] = "synthetic"
    frame["estimated_session"] = [
        "T1", "T1", "T2", "T2", "T3", "T3"
    ]

    outputs = predict_all_models(
        frame, models
    )

    np.testing.assert_allclose(
        outputs["lr_ba"]["scores"],
        targets,
        rtol=1e-9,
        atol=1e-9,
    )

    assert outputs["rms"]["predictions"].tolist() == [
        1, 1, 0, 1, 1, 0
    ]

    assert outputs["lr_ba"]["predictions"].tolist() == [
        0, 0, 1, 0, 0, 1
    ]

    assert outputs["lr_recall"]["predictions"].tolist() == [
        0, 1, 1, 0, 1, 1
    ]

    print("Synthetic threshold decisions: PASS")

    for i in range(len(frame)):
        features = frame.loc[
            i, FEATURE_COLUMNS
        ].to_dict()

        for key in models:
            model = models[key]

            if key == "rms":
                single = predict_rms(
                    features,
                    model["metadata"],
                )
            else:
                single = predict_lr(
                    features,
                    model["pipeline"],
                    model["metadata"],
                )

                assert np.isclose(
                    single["score"],
                    outputs[key]["scores"][i],
                    rtol=1e-9,
                    atol=1e-9,
                )

            assert (
                single["prediction"]
                == outputs[key]["predictions"][i]
            )

    print("Single vs batch inference: PASS")

    metrics = evaluate_all_models(
        frame, outputs
    )

    for key, result in metrics.items():
        assert result["n_samples"] == 6
        assert result["session_support"] == 3
        assert result["normal_session_support"] == 2
        assert result["fault_session_support"] == 2

        assert np.isclose(
            result["roc_auc"], 0.5
        )

        assert np.isclose(
            result["average_precision"], 0.5
        )

    print("Ranking metrics and session support: PASS")

    for actual_class in [0, 1]:
        indices = np.flatnonzero(
            frame["binary_label"].eq(
                actual_class
            ).to_numpy()
        )

        subset = frame.iloc[indices]

        for key in models:
            result = evaluate_predictions(
                subset,
                outputs[key]["scores"][indices],
                outputs[key]["predictions"][indices],
            )

            assert result["roc_auc"] is None
            assert result["average_precision"] is None
            assert result["balanced_accuracy"] is None
            assert result["macro_f1"] is None

            if actual_class == 0:
                assert result["fault_recall"] is None
                assert result["false_negative_rate"] is None
            else:
                assert result["specificity"] is None
                assert result["false_positive_rate"] is None

    print("Single-class metric handling: PASS")

    benchmark = benchmark_inference(
        frame, models, warmup=1, repeats=3
    )

    for result in benchmark.values():
        assert result["batch_median_ms"] >= 0
        assert result["n_samples"] == 6

    assert len(get_model_sizes()) == 3

    print("Benchmark and model sizes: PASS")
    print("\nFORMAL EVALUATION SELF-TEST PASSED")


# 10. Metadata for reproducibility

def create_run_metadata(mode, hashes):
    return {
        "mode": mode,
        "created_at_utc": datetime.now(
            timezone.utc
        ).isoformat(),
        "python": platform.python_version(),
        "platform": platform.platform(),
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "scikit_learn": sklearn.__version__,
        "joblib": joblib.__version__,
        "feature_columns": list(FEATURE_COLUMNS),
        "thresholds": EXPECTED_THRESHOLDS,
        "fixed_file_sha256": hashes,
        "rms_score_definition": "-mean_rms",
        "lr_score_definition": "predict_proba class 1",
        "single_class_policy": (
            "BA, macro F1, ROC-AUC and AP are N/A. "
            "Precision and accuracy have limited interpretation."
        ),
        "session_definition": (
            "Unique equipment, sensor and estimated_session"
        ),
        "equipment_alias_definition": (
            "E01-E08 assigned to sorted equipment/sensor pairs; "
            "not original sensor aliases"
        ),
        "supplementary_policy": (
            "Supplementary validation sets are subsets of main_val"
        ),
        "benchmark_scope": (
            "Batch inference and threshold decision only; "
            "excludes file loading, feature extraction, "
            "model loading and input preparation"
        ),
        "lr_score_equality_checked": True,
        "fixed_file_integrity_checked": True,
        "retraining_performed": False,
    }


# 11. Save results without overwriting

def save_outputs(csv_tables, json_name, payload):
    RESULT_DIR.mkdir(
        parents=True, exist_ok=True
    )

    names = list(csv_tables) + [json_name]

    for name in names:
        if (RESULT_DIR / name).exists():
            raise FileExistsError(
                f"Result already exists: {name}"
            )

    created = []

    try:
        for name, records in csv_tables.items():
            path = RESULT_DIR / name

            # Confusion matrix is stored in JSON.
            # CSV retains TN, FP, FN and TP separately.
            clean_records = [
                {
                    key: value
                    for key, value in record.items()
                    if key != "confusion_matrix"
                }
                for record in records
            ]

            with path.open(
                "x",
                encoding="utf-8-sig",
                newline="",
            ) as f:
                created.append(path)

                pd.DataFrame(
                    clean_records
                ).to_csv(
                    f,
                    index=False,
                    na_rep="N/A",
                )

        json_path = RESULT_DIR / json_name

        with json_path.open(
            "x",
            encoding="utf-8",
        ) as f:
            created.append(json_path)

            json.dump(
                payload,
                f,
                indent=2,
                ensure_ascii=False,
                allow_nan=False,
            )

    except Exception:
        # Remove only files created by this failed run.
        for path in created:
            path.unlink(missing_ok=True)
        raise

    for path in created:
        print(
            "[SAVED]",
            path.relative_to(PROJECT_ROOT),
        )


# 12. Run one official evaluation mode

def run_evaluation(mode):
    for name in OUTPUT_FILES[mode]:
        if (RESULT_DIR / name).exists():
            raise FileExistsError(
                f"Result already exists: {name}"
            )

    print("=== FIXED FILE HASHES BEFORE RUN ===")

    before = get_fixed_file_hashes()

    print("Loading existing feature dataset...")

    df = load_dataset()

    models = load_evaluation_models()

    csv_tables = {}
    payload = {}

    if mode == "main":
        frame, outputs, records = evaluate_dataset(
            df,
            "main_val",
            models,
        )

        print_records(records)

        benchmark = benchmark_inference(
            frame,
            models,
        )

        sizes = get_model_sizes()

        csv_tables["main_metrics.csv"] = records

        csv_tables["inference_benchmark.csv"] = [
            {"model_key": key, **value}
            for key, value in benchmark.items()
            if value is not None
        ]

        csv_tables["model_sizes.csv"] = [
            {"model_key": key, **value}
            for key, value in sizes.items()
        ]

        payload.update({
            "metrics": records,
            "benchmark": benchmark,
            "model_sizes": sizes,
        })

        print("\n=== INFERENCE BENCHMARK ===")

        for key, value in benchmark.items():
            print(
                f"{key}: "
                f"{value['batch_median_ms']:.6f} ms/batch | "
                f"{value['per_sample_mean_us']:.6f} us/sample"
            )

        print("\n=== MODEL SIZES ===")

        for key, value in sizes.items():
            print(
                f"{key}: {value['size_bytes']} bytes"
            )

    elif mode == "supplementary":
        records = []

        for name in [
            "main_val_no_common",
            "main_val_no_sample",
            "main_val_no_common_no_sample",
        ]:
            _, _, result = evaluate_dataset(
                df,
                name,
                models,
            )

            records.extend(result)

        print_records(records)

        csv_tables[
            "supplementary_metrics.csv"
        ] = records

        payload["metrics"] = records

    elif mode == "breakdown":
        equipment, faults = evaluate_breakdown(
            df,
            models,
        )

        print_records(equipment)
        print_records(faults)

        csv_tables[
            "equipment_metrics.csv"
        ] = equipment

        csv_tables[
            "fault_type_metrics.csv"
        ] = faults

        payload["equipment_metrics"] = equipment
        payload["fault_type_metrics"] = faults

    elif mode == "separate":
        records = []

        for name in [
            "s001_validation",
            "s001_validation_no_sample",
            "s001_training",
        ]:
            _, _, result = evaluate_dataset(
                df,
                name,
                models,
            )

            records.extend(result)

        print_records(records)

        csv_tables[
            "separate_metrics.csv"
        ] = records

        payload["metrics"] = records

    else:
        raise ValueError(f"Unknown mode: {mode}")

    print("\n=== FIXED FILE INTEGRITY CHECK ===")

    after = get_fixed_file_hashes()

    if before != after:
        raise RuntimeError(
            "Fixed model or dataset file changed"
        )

    print("Fixed model and dataset hashes: PASS")

    payload["run_metadata"] = create_run_metadata(
        mode,
        before,
    )

    save_outputs(
        csv_tables,
        f"{mode}_evaluation.json",
        payload,
    )

    print(
        f"\nFORMAL EVALUATION {mode.upper()} PASSED"
    )


# 13. Command-line interface

def main():
    parser = argparse.ArgumentParser(
        description=(
            "Evaluate fixed motor health diagnosis models"
        )
    )

    parser.add_argument(
        "mode",
        choices=[
            "self-test",
            "main",
            "supplementary",
            "breakdown",
            "separate",
        ],
    )

    args = parser.parse_args()

    if args.mode == "self-test":
        run_self_test()
    else:
        run_evaluation(args.mode)

    return 0


if __name__ == "__main__":
    sys.exit(main())
