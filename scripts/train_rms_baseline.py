
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
from sklearn.metrics import roc_curve

from src.model_metrics import evaluate_binary, print_metrics


DATA_DIR = Path("local_data/full_2p2kw")

DATA_PATH = DATA_DIR / "full_learning_dataset.csv"
SPLIT_PATH = DATA_DIR / "internal_split_reference.csv"
OUTPUT_PATH = DATA_DIR / "rms_baseline_result.json"


def load_internal_data():
    """Load RMS features using the fixed internal split."""

    columns = [
        "main_train",
        "train_group",
        "mean_rms",
        "binary_label",
    ]

    df = pd.read_csv(
        DATA_PATH,
        usecols=columns,
        dtype={"train_group": "string"},
    )

    df = df.loc[df["main_train"] == True].copy()

    reference = pd.read_csv(
        SPLIT_PATH,
        dtype={"train_group": "string"},
    )

    assert len(df) == 253492
    assert len(reference) == 10904
    assert reference["train_group"].is_unique

    assert set(df["train_group"]) == set(
        reference["train_group"]
    )

    assert set(reference["internal_split"]) == {
        "train", "validation"
    }

    df = df.merge(
        reference,
        on="train_group",
        how="left",
        validate="many_to_one",
    )

    assert df["internal_split"].notna().all()
    assert np.isfinite(df["mean_rms"]).all()

    train = df.loc[
        df["internal_split"] == "train"
    ].copy()

    val = df.loc[
        df["internal_split"] == "validation"
    ].copy()

    assert len(train) == 204533
    assert len(val) == 48959

    assert set(train["binary_label"]) == {0, 1}
    assert set(val["binary_label"]) == {0, 1}

    return train, val


def fit_rms_threshold(x, y):
    """Select direction and threshold using training data."""

    candidates = []

    for direction, sign in [
        ("high", 1),
        ("low", -1),
    ]:
        scores = sign * x

        fpr, tpr, thresholds = roc_curve(
            y,
            scores,
            pos_label=1,
            drop_intermediate=False,
        )

        balanced_accuracy = (
            tpr + 1 - fpr
        ) / 2

        # Exclude non-finite thresholds
        valid = np.flatnonzero(
            np.isfinite(thresholds)
        )

        best_ba = balanced_accuracy[valid].max()

        # Prefer higher fault recall when BA is tied
        tied = valid[
            np.isclose(
                balanced_accuracy[valid],
                best_ba,
                rtol=0,
                atol=1e-12,
            )
        ]

        index = tied[np.argmax(tpr[tied])]

        candidates.append({
            "direction": direction,
            "threshold": float(
                sign * thresholds[index]
            ),
            "balanced_accuracy": float(
                balanced_accuracy[index]
            ),
            "fault_recall": float(tpr[index]),
        })

    # Prefer higher RMS direction in a complete tie
    best = max(
        candidates,
        key=lambda c: (
            round(c["balanced_accuracy"], 12),
            round(c["fault_recall"], 12),
            c["direction"] == "high",
        ),
    )

    return best


def predict_rms(x, threshold, direction):
    """Predict normal=0 or fault=1."""

    if direction == "high":
        return (x >= threshold).astype(int)

    if direction == "low":
        return (x <= threshold).astype(int)

    raise ValueError("Invalid threshold direction.")


def main():
    if OUTPUT_PATH.exists():
        raise FileExistsError(
            f"Result already exists: {OUTPUT_PATH}"
        )

    train, val = load_internal_data()

    x_train = train["mean_rms"].to_numpy()
    y_train = train["binary_label"].to_numpy()

    x_val = val["mean_rms"].to_numpy()
    y_val = val["binary_label"].to_numpy()

    print("=== RMS BASELINE ===")
    print("Training samples:", len(x_train))
    print("Validation samples:", len(x_val))

    # 1. Fit threshold using internal training only
    start = perf_counter()

    model = fit_rms_threshold(x_train, y_train)

    training_time = perf_counter() - start

    threshold = model["threshold"]
    direction = model["direction"]

    print("\n=== SELECTED THRESHOLD ===")
    print("Feature: mean_rms")
    print("Threshold:", threshold)
    print("Direction:", direction)

    if direction == "high":
        print("Fault condition: mean_rms >= threshold")
    else:
        print("Fault condition: mean_rms <= threshold")

    # 2. Evaluate internal training data
    train_pred = predict_rms(
        x_train, threshold, direction
    )

    train_metrics = evaluate_binary(
        y_train, train_pred
    )

    assert np.isclose(
        train_metrics["balanced_accuracy"],
        model["balanced_accuracy"],
    )

    print("\n=== INTERNAL TRAINING RESULTS ===")
    print_metrics(train_metrics)

    # 3. Evaluate internal validation data
    start = perf_counter()

    val_pred = predict_rms(
        x_val, threshold, direction
    )

    inference_time = perf_counter() - start

    val_metrics = evaluate_binary(
        y_val, val_pred
    )

    print("\n=== INTERNAL VALIDATION RESULTS ===")
    print_metrics(val_metrics)

    # 4. Measure execution time
    inference_us_per_sample = (
        inference_time / len(x_val) * 1e6
    )

    print("\n=== EXECUTION TIME ===")
    print(f"Training time: {training_time:.6f} s")
    print(f"Inference time: {inference_time:.6f} s")
    print(
        "Inference per sample:"
        f" {inference_us_per_sample:.6f} us"
    )

    # 5. Save model settings and aggregate results
    result = {
        "model": "RMS threshold baseline",
        "feature": "mean_rms",
        "threshold": threshold,
        "direction": direction,
        "selection_metric": "balanced_accuracy",
        "fit_dataset": "internal_train",
        "training_metrics": train_metrics,
        "validation_metrics": val_metrics,
        "training_time_s": training_time,
        "inference_time_s": inference_time,
        "inference_us_per_sample": inference_us_per_sample,
    }

    with OUTPUT_PATH.open("x", encoding="utf-8") as f:
        json.dump(
            result,
            f,
            indent=4,
            allow_nan=False,
        )

    print("\nSaved:", OUTPUT_PATH)
    print("RMS BASELINE TRAINING PASSED")


if __name__ == "__main__":
    main()
