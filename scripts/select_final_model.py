
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit

from src.feature_extractor import FEATURE_COLUMNS
from src.model_metrics import evaluate_binary, print_metrics

from scripts.train_logistic_regression import load_internal_data


DATA_DIR = Path("local_data/full_2p2kw")

INPUT_PATH = DATA_DIR / "logistic_regression_result.json"
OUTPUT_PATH = DATA_DIR / "selected_model_config.json"

FEATURES = list(FEATURE_COLUMNS)

THRESHOLDS = np.arange(5, 96) / 100


def calculate_scores(X, model):
    """Calculate logistic regression scores directly."""

    assert model["feature_columns"] == FEATURES

    mean = np.asarray(model["scaler_mean"])
    scale = np.asarray(model["scaler_scale"])
    weights = np.asarray(model["weights"])
    bias = model["bias"]

    assert mean.shape == (17,)
    assert scale.shape == (17,)
    assert weights.shape == (17,)
    assert np.all(scale > 0)

    # 1. Standardization
    X_scaled = (X.to_numpy() - mean) / scale

    # 2. Weighted sum
    z = X_scaled @ weights + bias

    # 3. Sigmoid
    scores = expit(z)

    assert np.isfinite(scores).all()

    return scores


def selection_key(candidate):
    """Rank candidates using internal validation only."""

    metrics = candidate["metrics"]

    return (
        round(metrics["balanced_accuracy"], 12),
        round(metrics["fault_recall"], 12),
        -abs(candidate["threshold"] - 0.5),
    )


def search_threshold(model, X_val, y_val):
    """Search classification thresholds."""

    scores = calculate_scores(X_val, model)

    # Verify direct inference against previous results
    original_pred = (scores >= 0.5).astype(int)

    original_metrics = evaluate_binary(
        y_val, original_pred
    )

    assert (
        original_metrics["confusion_matrix"]
        == model["validation_metrics"]["confusion_matrix"]
    )

    print("\nMODEL:", model["model"])
    print("Original prediction check: PASS")

    candidates = []

    for threshold in THRESHOLDS:

        predictions = (
            scores >= threshold
        ).astype(int)

        metrics = evaluate_binary(
            y_val, predictions
        )

        candidates.append({
            "model": model["model"],
            "class_weight": model["class_weight"],
            "threshold": float(threshold),
            "metrics": metrics,
        })

    best = max(
        candidates,
        key=selection_key,
    )

    print("\n=== BEST THRESHOLD ===")
    print("Threshold:", best["threshold"])

    print_metrics(best["metrics"])

    return best


def main():

    if OUTPUT_PATH.exists():
        raise FileExistsError(
            f"Result already exists: {OUTPUT_PATH}"
        )

    # Load only internal validation features for selection
    _, _, X_val, y_val = load_internal_data()

    assert X_val.shape == (48959, 17)

    with INPUT_PATH.open("r", encoding="utf-8") as f:
        models = json.load(f)

    assert len(models) == 2

    print("\n=== THRESHOLD SEARCH ===")
    print("Validation samples:", len(X_val))
    print("Threshold candidates per model:", len(THRESHOLDS))

    best_results = []

    for model in models:

        best = search_threshold(
            model, X_val, y_val
        )

        best_results.append(best)

    # Compare best settings of both models
    comparison = []

    for result in best_results:

        metrics = result["metrics"]

        comparison.append({
            "model": result["model"],
            "threshold": result["threshold"],
            "accuracy_pct": 100 * metrics["accuracy"],
            "balanced_accuracy_pct": (
                100 * metrics["balanced_accuracy"]
            ),
            "fault_recall_pct": (
                100 * metrics["fault_recall"]
            ),
            "specificity_pct": (
                100 * metrics["specificity"]
            ),
            "fpr_pct": (
                100 * metrics["false_positive_rate"]
            ),
            "macro_f1_pct": (
                100 * metrics["macro_f1"]
            ),
        })

    print("\n=== OPTIMIZED MODEL COMPARISON ===")

    print(
        pd.DataFrame(comparison)
        .round(4)
        .to_string(index=False)
    )

    # Select final configuration
    selected = max(
        best_results,
        key=selection_key,
    )

    print("\n=== SELECTED FINAL CONFIGURATION ===")
    print("Model:", selected["model"])
    print("Class weight:", selected["class_weight"])
    print("Threshold:", selected["threshold"])

    print_metrics(selected["metrics"])

    config = {
        "model": selected["model"],
        "model_type": "LogisticRegression",
        "feature_columns": FEATURES,
        "standardization": "StandardScaler",
        "solver": "lbfgs",
        "C": 1.0,
        "alpha": 1.0,
        "max_iter": 2000,
        "random_state": 42,
        "class_weight": selected["class_weight"],
        "threshold": selected["threshold"],
        "selection_metric": "balanced_accuracy",
        "selection_dataset": "internal_validation",
        "threshold_candidates": THRESHOLDS.tolist(),
        "validation_metrics": selected["metrics"],
        "candidate_results": best_results,
    }

    with OUTPUT_PATH.open("x", encoding="utf-8") as f:
        json.dump(
            config,
            f,
            indent=4,
            allow_nan=False,
        )

    print("\nSaved:", OUTPUT_PATH)
    print("FINAL MODEL SELECTION PASSED")


if __name__ == "__main__":
    main()
