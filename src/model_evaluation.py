import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
)

from src.feature_extractor import FEATURE_COLUMNS
from src.model_metrics import evaluate_binary, safe_divide
from src.model_inference import load_lr_model, load_rms_model


# 1. Evaluation configuration

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODEL_DIR = PROJECT_ROOT / "models"

MODEL_PATHS = {
    "rms": MODEL_DIR / "final_rms_baseline.json",
    "lr_ba": MODEL_DIR / "final_logistic_regression.joblib",
    "lr_recall": MODEL_DIR / "improved" / "experiment_a_lr_balanced.joblib",
}

MODEL_NAMES = {
    "rms": "RMS Baseline",
    "lr_ba": "LR - BA Priority",
    "lr_recall": "LR - Recall Priority",
}

EXPECTED_THRESHOLDS = {
    "rms": 2.4944096365475175,
    "lr_ba": 0.58,
    "lr_recall": 0.5273477896428644,
}

SESSION_COLUMNS = [
    "equipment",
    "sensor",
    "estimated_session",
]


# 2. Load and validate saved models

def load_evaluation_models():
    rms_metadata = load_rms_model()
    base_pipeline, base_metadata = load_lr_model()

    improved_bundle = joblib.load(
        MODEL_PATHS["lr_recall"]
    )

    models = {
        "rms": {
            "pipeline": None,
            "metadata": rms_metadata,
        },
        "lr_ba": {
            "pipeline": base_pipeline,
            "metadata": base_metadata,
        },
        "lr_recall": {
            "pipeline": improved_bundle["pipeline"],
            "metadata": improved_bundle["metadata"],
        },
    }

    for key, model in models.items():
        metadata = model["metadata"]
        threshold = float(metadata["threshold"])

        if threshold != EXPECTED_THRESHOLDS[key]:
            raise ValueError(f"Unexpected threshold: {key}")

        if key == "rms":
            if metadata["feature"] != "mean_rms":
                raise ValueError("Invalid RMS feature")

            if metadata["direction"] != "low":
                raise ValueError("Invalid RMS direction")

            continue

        pipeline = model["pipeline"]

        if list(metadata["feature_columns"]) != list(FEATURE_COLUMNS):
            raise ValueError(f"Invalid metadata feature order: {key}")

        if list(pipeline.feature_names_in_) != list(FEATURE_COLUMNS):
            raise ValueError(f"Invalid pipeline feature order: {key}")

        if pipeline.n_features_in_ != 17:
            raise ValueError("Invalid feature count")

        if not np.array_equal(pipeline.classes_, [0, 1]):
            raise ValueError("Invalid pipeline classes")

        if metadata["classes"] != [0, 1]:
            raise ValueError("Invalid metadata classes")

        if metadata["fit_dataset"] != "main_train":
            raise ValueError("Invalid training dataset")

        if metadata["training_samples"] != 253492:
            raise ValueError("Invalid training support")

    return models


# 3. Prepare batch inference inputs

def prepare_inputs(frame):
    if frame.empty:
        raise ValueError("Empty evaluation dataset")

    if not frame.columns.is_unique:
        raise ValueError("Duplicate dataset columns")

    missing = [
        name for name in FEATURE_COLUMNS
        if name not in frame.columns
    ]

    if missing:
        raise ValueError(f"Missing feature columns: {missing}")

    X = frame.loc[:, FEATURE_COLUMNS].astype(np.float64)

    if X.shape[1] != 17:
        raise ValueError("Invalid feature count")

    if not np.isfinite(X.to_numpy()).all():
        raise ValueError("Non-finite feature values")

    rms_values = X["mean_rms"].to_numpy(dtype=np.float64)

    if (rms_values < 0).any():
        raise ValueError("Negative RMS values")

    return X, rms_values


# 4. Batch inference

def infer_batch(model_key, model, X, rms_values):
    metadata = model["metadata"]
    threshold = float(metadata["threshold"])

    if model_key == "rms":
        scores = -rms_values
        predictions = (
            rms_values <= threshold
        ).astype(np.int8)

    elif model_key in ("lr_ba", "lr_recall"):
        pipeline = model["pipeline"]
        scores = pipeline.predict_proba(X)[:, 1]

        predictions = (
            scores >= threshold
        ).astype(np.int8)

    else:
        raise ValueError(f"Unknown model: {model_key}")

    return scores, predictions


def predict_all_models(frame, models):
    X, rms_values = prepare_inputs(frame)
    outputs = {}

    for key, model in models.items():
        scores, predictions = infer_batch(
            key, model, X, rms_values
        )

        if scores.shape != (len(frame),):
            raise ValueError("Invalid score shape")

        if predictions.shape != (len(frame),):
            raise ValueError("Invalid prediction shape")

        if not np.isfinite(scores).all():
            raise ValueError("Non-finite model scores")

        if not np.isin(predictions, [0, 1]).all():
            raise ValueError("Invalid predictions")

        if key != "rms":
            if ((scores < 0) | (scores > 1)).any():
                raise ValueError("Invalid LR score range")

        outputs[key] = {
            "scores": scores,
            "predictions": predictions,
        }

    validate_lr_outputs(outputs)

    return outputs


# 5. Validate both LR outputs

def validate_lr_outputs(outputs):
    base = outputs["lr_ba"]
    improved = outputs["lr_recall"]

    if not np.array_equal(
        base["scores"], improved["scores"]
    ):
        raise ValueError("LR scores are not identical")

    if (
        improved["predictions"] < base["predictions"]
    ).any():
        raise ValueError("Invalid LR prediction relationship")


# 6. Count estimated-session support

def count_sessions(frame):
    session_data = frame.loc[:, SESSION_COLUMNS]

    if session_data.isna().any().any():
        raise ValueError("Missing estimated-session information")

    return int(session_data.drop_duplicates().shape[0])


def get_session_support(frame):
    normal = frame["binary_label"].eq(0)
    fault = frame["binary_label"].eq(1)

    return {
        "session_support": count_sessions(frame),
        "normal_session_support": count_sessions(frame.loc[normal]),
        "fault_session_support": count_sessions(frame.loc[fault]),
    }


# 7. Calculate evaluation metrics

def evaluate_predictions(frame, scores, predictions):
    y_true = frame["binary_label"].to_numpy()

    scores = np.asarray(scores)
    predictions = np.asarray(predictions)

    if scores.shape != y_true.shape:
        raise ValueError("Score length mismatch")

    if not np.isfinite(scores).all():
        raise ValueError("Non-finite evaluation scores")

    metrics = evaluate_binary(y_true, predictions)

    fn = metrics["fn"]
    tp = metrics["tp"]

    metrics["false_negative_rate"] = safe_divide(
        fn, fn + tp
    )

    if (
        metrics["normal_support"] > 0
        and metrics["fault_support"] > 0
    ):
        metrics["roc_auc"] = float(
            roc_auc_score(y_true, scores)
        )

        metrics["average_precision"] = float(
            average_precision_score(y_true, scores)
        )

    else:
        metrics["roc_auc"] = None
        metrics["average_precision"] = None

    metrics.update(get_session_support(frame))

    validate_metrics(metrics)

    return metrics


# 8. Validate calculated metrics

def validate_metrics(metrics):
    tn = metrics["tn"]
    fp = metrics["fp"]
    fn = metrics["fn"]
    tp = metrics["tp"]

    if tn + fp + fn + tp != metrics["n_samples"]:
        raise ValueError("Confusion matrix support mismatch")

    if tn + fp != metrics["normal_support"]:
        raise ValueError("Normal support mismatch")

    if tp + fn != metrics["fault_support"]:
        raise ValueError("Fault support mismatch")

    recall = metrics["fault_recall"]
    fnr = metrics["false_negative_rate"]
    specificity = metrics["specificity"]
    fpr = metrics["false_positive_rate"]

    if recall is not None:
        if fnr is None or not np.isclose(recall + fnr, 1.0):
            raise ValueError("Recall + FNR must equal 1")

    if specificity is not None:
        if fpr is None or not np.isclose(specificity + fpr, 1.0):
            raise ValueError("Specificity + FPR must equal 1")

    metric_keys = [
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
    ]

    for key in metric_keys:
        value = metrics[key]

        if value is not None:
            if not np.isfinite(value):
                raise ValueError(f"Non-finite metric: {key}")

            if not 0 <= value <= 1:
                raise ValueError(f"Invalid metric range: {key}")


# 9. Evaluate all three decision methods

def evaluate_all_models(frame, outputs):
    validate_lr_outputs(outputs)

    results = {}

    for key, output in outputs.items():
        results[key] = evaluate_predictions(
            frame,
            output["scores"],
            output["predictions"],
        )

    base = results["lr_ba"]
    improved = results["lr_recall"]

    for metric in ["roc_auc", "average_precision"]:
        if base[metric] != improved[metric]:
            raise ValueError(f"LR ranking metric mismatch: {metric}")

    if improved["fn"] > base["fn"]:
        raise ValueError("Improved LR FN increased")

    if improved["fp"] < base["fp"]:
        raise ValueError("Improved LR FP decreased")

    return results


# 10. Benchmark batch inference time

def benchmark_inference(
    frame,
    models,
    warmup=2,
    repeats=7,
):
    if warmup < 0 or repeats < 1:
        raise ValueError("Invalid benchmark configuration")

    X, rms_values = prepare_inputs(frame)
    results = {}

    for key, model in models.items():

        for _ in range(warmup):
            infer_batch(key, model, X, rms_values)

        elapsed_ms = []

        for _ in range(repeats):
            start = time.perf_counter()

            infer_batch(key, model, X, rms_values)

            end = time.perf_counter()

            elapsed_ms.append((end - start) * 1000)

        median_ms = float(np.median(elapsed_ms))

        results[key] = {
            "model": MODEL_NAMES[key],
            "n_samples": int(len(frame)),
            "warmup_runs": int(warmup),
            "timed_runs": int(repeats),
            "batch_median_ms": median_ms,
            "batch_min_ms": float(np.min(elapsed_ms)),
            "batch_max_ms": float(np.max(elapsed_ms)),
            "per_sample_mean_us": median_ms * 1000 / len(frame),
            "all_batch_times_ms": elapsed_ms,
        }

    return results


# 11. Get saved model file sizes

def get_model_sizes():
    results = {}

    for key, path in MODEL_PATHS.items():
        results[key] = {
            "model": MODEL_NAMES[key],
            "file": path.relative_to(PROJECT_ROOT).as_posix(),
            "size_bytes": int(path.stat().st_size),
        }

    return results
