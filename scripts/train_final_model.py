
import json
import platform
import warnings

from pathlib import Path
from time import perf_counter

import joblib
import numpy as np
import pandas as pd
import scipy
import sklearn

from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.feature_extractor import FEATURE_COLUMNS
from src.model_metrics import evaluate_binary, print_metrics

from scripts.train_logistic_regression import load_internal_data
from scripts.select_final_model import calculate_scores
from scripts.train_rms_baseline import (
    fit_rms_threshold,
    predict_rms,
)


DATA_DIR = Path("local_data/full_2p2kw")
MODEL_DIR = Path("models")

DATA_PATH = DATA_DIR / "full_learning_dataset.csv"
CONFIG_PATH = DATA_DIR / "selected_model_config.json"
PREVIOUS_PATH = DATA_DIR / "logistic_regression_result.json"

LR_MODEL_PATH = MODEL_DIR / "final_logistic_regression.joblib"
LR_JSON_PATH = MODEL_DIR / "final_logistic_regression.json"
RMS_MODEL_PATH = MODEL_DIR / "final_rms_baseline.json"

FEATURES = list(FEATURE_COLUMNS)


def read_json(path):

    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def save_json(path, data):

    with path.open("x", encoding="utf-8") as f:
        json.dump(
            data,
            f,
            indent=4,
            allow_nan=False,
        )


def get_environment():

    return {
        "python": platform.python_version(),
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "scipy": scipy.__version__,
        "scikit_learn": sklearn.__version__,
        "joblib": joblib.__version__,
    }


def load_full_training_data():

    columns = FEATURES + [
        "main_train",
        "binary_label",
        "train_group",
    ]

    df = pd.read_csv(
        DATA_PATH,
        usecols=columns,
    )

    df = df.loc[df["main_train"] == True].copy()

    assert len(df) == 253492
    assert df["train_group"].nunique() == 10904

    assert df["binary_label"].value_counts().to_dict() == {
        0: 190772,
        1: 62720,
    }

    X = df[FEATURES]
    y = df["binary_label"]

    assert X.shape == (253492, 17)
    assert np.isfinite(X.to_numpy()).all()

    return X, y


def create_model(config):

    return Pipeline([
        ("scaler", StandardScaler()),
        (
            "classifier",
            LogisticRegression(
                solver=config["solver"],
                alpha=config["alpha"],
                max_iter=config["max_iter"],
                class_weight=config["class_weight"],
                random_state=config["random_state"],
            ),
        ),
    ])


def fit_model(model, X, y):

    start = perf_counter()

    with warnings.catch_warnings():
        warnings.simplefilter("error", ConvergenceWarning)
        model.fit(X, y)

    return perf_counter() - start


def verify_alpha(config):

    """Verify that alpha=1 reproduces the old C=1 model."""

    X_train, y_train, X_val, _ = load_internal_data()

    previous_models = read_json(PREVIOUS_PATH)

    previous = next(
        item for item in previous_models
        if item["model"] == config["model"]
    )

    old_scores = calculate_scores(X_val, previous)

    model = create_model(config)
    fit_model(model, X_train, y_train)

    new_scores = model.predict_proba(X_val)[:, 1]

    max_difference = np.max(
        np.abs(old_scores - new_scores)
    )

    print("\n=== C / ALPHA COMPATIBILITY ===")
    print("Previous C:", previous["C"])
    print("New alpha:", config["alpha"])
    print("Maximum score difference:", max_difference)

    assert np.allclose(
        old_scores,
        new_scores,
        rtol=1e-5,
        atol=1e-6,
    )

    threshold = config["threshold"]

    assert np.array_equal(
        old_scores >= threshold,
        new_scores >= threshold,
    )

    print("C / ALPHA COMPATIBILITY PASSED")


def train_final_lr(X, y, config):

    model = create_model(config)

    training_time = fit_model(model, X, y)

    scaler = model.named_steps["scaler"]
    classifier = model.named_steps["classifier"]

    assert classifier.classes_.tolist() == [0, 1]
    assert classifier.coef_.shape == (1, 17)
    assert np.isfinite(classifier.coef_).all()

    threshold = config["threshold"]

    start = perf_counter()

    scores = model.predict_proba(X)[:, 1]
    predictions = (scores >= threshold).astype(int)

    inference_time = perf_counter() - start

    assert np.isfinite(scores).all()

    metrics = evaluate_binary(y, predictions)

    print("\n=== FINAL LOGISTIC REGRESSION ===")
    print("Training samples:", len(X))
    print("Threshold:", threshold)
    print("Class weight:", config["class_weight"])
    print("Optimization iterations:", classifier.n_iter_)
    print("Training time (s):", training_time)

    print_metrics(metrics)

    metadata = {
        "model": config["model"],
        "model_type": "LogisticRegression",
        "feature_columns": FEATURES,
        "classes": [0, 1],
        "threshold": threshold,
        "class_weight": config["class_weight"],
        "solver": config["solver"],
        "alpha": config["alpha"],
        "max_iter": config["max_iter"],
        "random_state": config["random_state"],
        "n_iter": classifier.n_iter_.tolist(),
        "weights": classifier.coef_[0].tolist(),
        "bias": float(classifier.intercept_[0]),
        "scaler_mean": scaler.mean_.tolist(),
        "scaler_scale": scaler.scale_.tolist(),
        "fit_dataset": "main_train",
        "training_samples": len(X),
        "training_time_s": training_time,
        "inference_time_s": inference_time,
        "training_metrics": metrics,
        "internal_selection_metrics": config["validation_metrics"],
        "environment": get_environment(),
    }

    # Save executable model and portable parameters
    bundle = {
        "pipeline": model,
        "metadata": metadata,
    }

    with LR_MODEL_PATH.open("xb") as f:
        joblib.dump(bundle, f)

    save_json(LR_JSON_PATH, metadata)

    # Reload the locally generated model
    loaded = joblib.load(LR_MODEL_PATH)

    loaded_scores = loaded["pipeline"].predict_proba(X)[:, 1]

    loaded_predictions = (
        loaded_scores >= loaded["metadata"]["threshold"]
    ).astype(int)

    assert np.array_equal(scores, loaded_scores)
    assert np.array_equal(predictions, loaded_predictions)

    # Verify direct inference from portable JSON
    json_metadata = read_json(LR_JSON_PATH)

    direct_scores = calculate_scores(X, json_metadata)

    assert np.allclose(
        scores,
        direct_scores,
        rtol=1e-10,
        atol=1e-12,
    )

    assert np.array_equal(
        predictions,
        (direct_scores >= threshold).astype(int),
    )

    print("\n=== LR RELOAD VERIFICATION ===")
    print("Joblib score match: PASS")
    print("Joblib prediction match: PASS")
    print("JSON direct score match: PASS")
    print("JSON direct prediction match: PASS")

    print(
        "Maximum direct score difference:",
        np.max(np.abs(scores - direct_scores)),
    )


def train_final_rms(X, y):

    x = X["mean_rms"].to_numpy()
    labels = y.to_numpy()

    start = perf_counter()

    model = fit_rms_threshold(x, labels)

    training_time = perf_counter() - start

    threshold = model["threshold"]
    direction = model["direction"]

    start = perf_counter()

    predictions = predict_rms(
        x,
        threshold,
        direction,
    )

    inference_time = perf_counter() - start

    metrics = evaluate_binary(labels, predictions)

    assert np.isclose(
        metrics["balanced_accuracy"],
        model["balanced_accuracy"],
    )

    print("\n=== FINAL RMS BASELINE ===")
    print("Training samples:", len(x))
    print("Threshold:", threshold)
    print("Direction:", direction)
    print("Training time (s):", training_time)

    print_metrics(metrics)

    result = {
        "model": "RMS threshold baseline",
        "feature": "mean_rms",
        "threshold": threshold,
        "direction": direction,
        "fit_dataset": "main_train",
        "training_samples": len(x),
        "training_time_s": training_time,
        "inference_time_s": inference_time,
        "training_metrics": metrics,
        "environment": get_environment(),
    }

    save_json(RMS_MODEL_PATH, result)

    loaded = read_json(RMS_MODEL_PATH)

    loaded_predictions = predict_rms(
        x,
        loaded["threshold"],
        loaded["direction"],
    )

    assert np.array_equal(
        predictions,
        loaded_predictions,
    )

    print("\n=== RMS RELOAD VERIFICATION ===")
    print("RMS prediction match: PASS")


def main():

    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    output_paths = [
        LR_MODEL_PATH,
        LR_JSON_PATH,
        RMS_MODEL_PATH,
    ]

    for path in output_paths:
        if path.exists():
            raise FileExistsError(
                f"Model already exists: {path}"
            )

    config = read_json(CONFIG_PATH)

    assert config["model"] == "LR Balanced"
    assert config["class_weight"] == "balanced"
    assert config["threshold"] == 0.58
    assert config["feature_columns"] == FEATURES
    assert config["alpha"] == 1.0

    # 1. Verify equivalent regularization setting
    verify_alpha(config)

    # 2. Load all eligible main training samples
    X, y = load_full_training_data()

    print("\n=== FULL TRAINING DATA ===")
    print("X shape:", X.shape)
    print("y shape:", y.shape)
    print(y.value_counts().sort_index())

    # 3. Train and save final models
    train_final_lr(X, y, config)
    train_final_rms(X, y)

    # 4. Report artifact sizes
    print("\n=== SAVED MODEL FILES ===")

    for path in output_paths:

        size = path.stat().st_size

        print(
            f"{path}: "
            f"{size} bytes "
            f"({size / 1024:.3f} KiB)"
        )

    print("\nFINAL MODEL TRAINING AND RELOAD PASSED")


if __name__ == "__main__":
    main()
