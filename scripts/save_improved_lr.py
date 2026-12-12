
import json
import hashlib
import subprocess

from copy import deepcopy
from pathlib import Path
from time import perf_counter

import joblib
import numpy as np

from src.feature_extractor import FEATURE_COLUMNS
from src.model_metrics import evaluate_binary, print_metrics

from scripts.train_final_model import (
    load_full_training_data,
)

from scripts.select_final_model import (
    calculate_scores,
)


# ============================================================
# 1. File configuration
# ============================================================

MODEL_DIR = Path("models")

ORIGINAL_JOBLIB = (
    MODEL_DIR / "final_logistic_regression.joblib"
)

ORIGINAL_JSON = (
    MODEL_DIR / "final_logistic_regression.json"
)

CONFIG_PATH = Path(
    "local_data/model_improvement/experiment_a/"
    "selected_improved_config.json"
)

OUTPUT_DIR = MODEL_DIR / "improved"

OUTPUT_JOBLIB = (
    OUTPUT_DIR / "experiment_a_lr_balanced.joblib"
)

OUTPUT_JSON = (
    OUTPUT_DIR / "experiment_a_lr_balanced.json"
)

FEATURES = list(FEATURE_COLUMNS)


# ============================================================
# 2. Utility functions
# ============================================================

def read_json(path):

    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def file_sha256(path):

    return hashlib.sha256(
        path.read_bytes()
    ).hexdigest()


def check_git_ignore(path):

    result = subprocess.run(
        [
            "git",
            "check-ignore",
            "--quiet",
            "--",
            path.as_posix(),
        ],
        check=False,
    )

    if result.returncode != 0:

        raise RuntimeError(
            f"Output is not confirmed as ignored: {path}"
        )


# ============================================================
# 3. Load and verify the existing final model
# ============================================================

def load_original_model(config):

    bundle = joblib.load(
        ORIGINAL_JOBLIB
    )

    pipeline = bundle["pipeline"]
    metadata = bundle["metadata"]

    original_json = read_json(
        ORIGINAL_JSON
    )

    assert metadata == original_json

    keys = [
        "model",
        "model_type",
        "feature_columns",
        "class_weight",
        "solver",
        "alpha",
        "max_iter",
        "random_state",
    ]

    for key in keys:

        assert metadata[key] == config[key], (
            f"Configuration mismatch: {key}"
        )

    assert metadata["fit_dataset"] == "main_train"

    assert metadata["training_samples"] == 253492

    assert metadata["class_weight"] == "balanced"

    assert metadata["threshold"] == 0.58

    assert config["threshold"] == (
        0.5273477896428644
    )

    assert metadata["feature_columns"] == FEATURES

    assert pipeline.classes_.tolist() == [0, 1]

    assert list(
        pipeline.feature_names_in_
    ) == FEATURES

    scaler = pipeline.named_steps["scaler"]

    classifier = pipeline.named_steps[
        "classifier"
    ]

    parameters = [
        ("weights", classifier.coef_[0]),
        ("bias", classifier.intercept_[0]),
        ("scaler_mean", scaler.mean_),
        ("scaler_scale", scaler.scale_),
        ("n_iter", classifier.n_iter_),
    ]

    for key, value in parameters:

        assert np.array_equal(
            np.asarray(metadata[key]),
            np.asarray(value),
        )

    print("Original model verification: PASS")

    return pipeline, metadata


# ============================================================
# 4. Recalculate training metrics
# ============================================================

def evaluate_thresholds(
    pipeline,
    original,
    config,
):

    X_train, y_train = (
        load_full_training_data()
    )

    assert X_train.shape == (253492, 17)

    assert X_train.columns.tolist() == FEATURES

    # Inference only: no model fitting
    start = perf_counter()

    scores = pipeline.predict_proba(
        X_train
    )[:, 1]

    inference_time = (
        perf_counter() - start
    )

    assert scores.shape == (253492,)

    assert np.isfinite(scores).all()

    # Cross-check mathematical inference
    direct_scores = calculate_scores(
        X_train, original
    )

    assert np.allclose(
        scores,
        direct_scores,
        rtol=0,
        atol=1e-12,
    )

    print("Direct inference check: PASS")

    old_threshold = original["threshold"]

    new_threshold = config["threshold"]

    old_predictions = (
        scores >= old_threshold
    ).astype(int)

    new_predictions = (
        scores >= new_threshold
    ).astype(int)

    old_metrics = evaluate_binary(
        y_train,
        old_predictions,
    )

    new_metrics = evaluate_binary(
        y_train,
        new_predictions,
    )

    # Reproduce the original training results
    assert (
        old_metrics["confusion_matrix"]
        == original["training_metrics"]["confusion_matrix"]
    )

    print("Original training metrics check: PASS")

    # A lower threshold cannot reduce positive predictions
    assert np.all(
        new_predictions >= old_predictions
    )

    assert new_metrics["tp"] >= old_metrics["tp"]
    assert new_metrics["fp"] >= old_metrics["fp"]

    assert new_metrics["fn"] <= old_metrics["fn"]
    assert new_metrics["tn"] <= old_metrics["tn"]

    changed = int(
        np.sum(
            old_predictions != new_predictions
        )
    )

    assert changed == (
        new_metrics["tp"] - old_metrics["tp"]
        + new_metrics["fp"] - old_metrics["fp"]
    )

    print("\n===== ORIGINAL TRAINING METRICS =====")
    print_metrics(old_metrics)

    print("\n===== IMPROVED TRAINING METRICS =====")
    print_metrics(new_metrics)

    print("\nChanged predictions:", changed)

    print(
        "Batch inference time (s):",
        round(inference_time, 6),
    )

    return (
        new_metrics,
        float(inference_time),
        changed,
    )


# ============================================================
# 5. Create improved metadata
# ============================================================

def create_metadata(
    original,
    config,
    training_metrics,
    inference_time,
    changed,
):

    metadata = deepcopy(original)

    metadata.update({

        "model": "LR Balanced Recall Priority",

        "model_id": config["model_id"],

        "experiment": "A",

        "threshold": config["threshold"],

        "previous_threshold": original["threshold"],

        "training_metrics": training_metrics,

        "inference_time_s": inference_time,

        "inference_time_definition": (
            "batch_predict_proba_on_main_train"
        ),

        "internal_selection_metrics": (
            config["validation_metrics"]
        ),

        "internal_selection_fit_dataset": (
            "internal_train"
        ),

        "selection_dataset": (
            "internal_validation"
        ),

        "selection_metric": (
            config["selection_metric"]
        ),

        "selection_reason": (
            config["selection_reason"]
        ),

        "internal_selection_roc_auc": (
            config["roc_auc"]
        ),

        "internal_selection_average_precision": (
            config["average_precision"]
        ),

        "target_recall": config["target_recall"],

        "target_fpr": config["target_fpr"],

        "target_achieved": config["target_achieved"],

        "reused_fitted_pipeline": True,

        "retrained": False,

        "training_time_definition": (
            "original_final_model_training_time"
        ),

        "training_changed_predictions": changed,

        "source_model": ORIGINAL_JOBLIB.as_posix(),

        "official_validation_evaluated": False,
    })

    # Verify that all fitted parameters are unchanged
    for key in (
        "weights",
        "bias",
        "scaler_mean",
        "scaler_scale",
        "n_iter",
        "class_weight",
        "solver",
        "alpha",
        "max_iter",
        "random_state",
        "training_samples",
        "training_time_s",
        "fit_dataset",
        "feature_columns",
        "classes",
    ):

        assert metadata[key] == original[key]

    return metadata


# ============================================================
# 6. Save the improved model separately
# ============================================================

def save_model(pipeline, metadata):

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    bundle = {
        "pipeline": pipeline,
        "metadata": metadata,
    }

    # Exclusive creation: no overwriting
    with OUTPUT_JSON.open(
        "x", encoding="utf-8"
    ) as f:

        json.dump(
            metadata,
            f,
            indent=4,
            allow_nan=False,
        )

    with OUTPUT_JOBLIB.open("xb") as f:

        joblib.dump(
            bundle,
            f,
        )

    print("\n===== SAVED FILES =====")

    for path in (
        OUTPUT_JSON,
        OUTPUT_JOBLIB,
    ):

        assert path.is_file()
        assert path.stat().st_size > 0

        print(
            path,
            "| Bytes:",
            path.stat().st_size,
        )


# ============================================================
# 7. Main execution
# ============================================================

def main():

    print(
        "===== SAVE EXPERIMENT A IMPROVED MODEL ====="
    )

    for path in (
        OUTPUT_JSON,
        OUTPUT_JOBLIB,
    ):

        if path.exists():

            raise FileExistsError(
                f"Output already exists: {path}"
            )

        check_git_ignore(path)

    print("Git ignore check: PASS")

    # Record original model hashes
    original_hashes = {
        path: file_sha256(path)
        for path in (
            ORIGINAL_JSON,
            ORIGINAL_JOBLIB,
        )
    }

    config = read_json(
        CONFIG_PATH
    )

    assert config["experiment"] == "A"

    assert config["class_weight"] == "balanced"

    assert config["official_validation_evaluated"] is False

    pipeline, original = (
        load_original_model(config)
    )

    (
        training_metrics,
        inference_time,
        changed,
    ) = evaluate_thresholds(
        pipeline,
        original,
        config,
    )

    metadata = create_metadata(
        original,
        config,
        training_metrics,
        inference_time,
        changed,
    )

    save_model(
        pipeline,
        metadata,
    )

    # Verify that original model files are unchanged
    for path, original_hash in original_hashes.items():

        assert (
            file_sha256(path)
            == original_hash
        )

    print("\nOriginal model file integrity: PASS")

    print("Pipeline reused: True")
    print("Model retrained: False")

    print(
        "Previous threshold:",
        original["threshold"],
    )

    print(
        "Improved threshold:",
        metadata["threshold"],
    )

    print("Official validation evaluated: False")

    print("\nIMPROVED MODEL SAVE PASSED")


if __name__ == "__main__":
    main()
