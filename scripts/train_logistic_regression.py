
import json
import warnings
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd

from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.feature_extractor import FEATURE_COLUMNS
from src.model_metrics import evaluate_binary, print_metrics


DATA_DIR = Path("local_data/full_2p2kw")

DATA_PATH = DATA_DIR / "full_learning_dataset.csv"
SPLIT_PATH = DATA_DIR / "internal_split_reference.csv"
OUTPUT_PATH = DATA_DIR / "logistic_regression_result.json"

SEED = 42
THRESHOLD = 0.5

FEATURES = list(FEATURE_COLUMNS)


def load_internal_data():
    """Load features using the fixed internal split."""

    columns = FEATURES + [
        "main_train",
        "train_group",
        "signal_hash",
        "binary_label",
    ]

    df = pd.read_csv(
        DATA_PATH,
        usecols=columns,
        dtype={
            "train_group": "string",
            "signal_hash": "string",
        },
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
    assert np.isfinite(df[FEATURES].to_numpy()).all()

    train = df.loc[
        df["internal_split"] == "train"
    ].copy()

    val = df.loc[
        df["internal_split"] == "validation"
    ].copy()

    # Check fixed split and data leakage
    assert len(train) == 204533
    assert len(val) == 48959

    assert train["train_group"].nunique() == 8723
    assert val["train_group"].nunique() == 2181

    assert train["binary_label"].value_counts().to_dict() == {
        0: 153677,
        1: 50856,
    }

    assert val["binary_label"].value_counts().to_dict() == {
        0: 37095,
        1: 11864,
    }

    group_overlap = (
        set(train["train_group"])
        & set(val["train_group"])
    )

    hash_overlap = (
        set(train["signal_hash"])
        & set(val["signal_hash"])
    )

    assert len(group_overlap) == 0
    assert len(hash_overlap) == 0

    print("Group overlap:", len(group_overlap))
    print("Signal hash overlap:", len(hash_overlap))

    X_train = train[FEATURES]
    y_train = train["binary_label"]

    X_val = val[FEATURES]
    y_val = val["binary_label"]

    return X_train, y_train, X_val, y_val


def create_model(class_weight):
    """Create preprocessing and classifier pipeline."""

    return Pipeline([
        ("scaler", StandardScaler()),
        (
            "classifier",
            LogisticRegression(
                solver="lbfgs",
                C=1.0,
                max_iter=2000,
                class_weight=class_weight,
                random_state=SEED,
            ),
        ),
    ])


def train_and_evaluate(
    name,
    class_weight,
    X_train,
    y_train,
    X_val,
    y_val,
):
    print("\n" + "=" * 60)
    print("MODEL:", name)
    print("Class weight:", class_weight)
    print("=" * 60)

    model = create_model(class_weight)

    # 1. Train scaler and classifier
    start = perf_counter()

    with warnings.catch_warnings():
        warnings.simplefilter("error", ConvergenceWarning)
        model.fit(X_train, y_train)

    training_time = perf_counter() - start

    classifier = model.named_steps["classifier"]
    scaler = model.named_steps["scaler"]

    assert classifier.classes_.tolist() == [0, 1]
    assert classifier.coef_.shape == (1, 17)
    assert classifier.intercept_.shape == (1,)
    assert scaler.mean_.shape == (17,)
    assert np.isfinite(classifier.coef_).all()
    assert np.isfinite(classifier.intercept_).all()

    print("\n=== MODEL PARAMETERS ===")
    print("Weight shape:", classifier.coef_.shape)
    print("Bias shape:", classifier.intercept_.shape)
    print("Optimization iterations:", classifier.n_iter_.tolist())
    print("Bias:", classifier.intercept_[0])

    # 2. Internal training evaluation
    train_scores = model.predict_proba(X_train)[:, 1]

    assert np.isfinite(train_scores).all()

    train_pred = (
        train_scores >= THRESHOLD
    ).astype(int)

    train_metrics = evaluate_binary(
        y_train, train_pred
    )

    print("\n=== INTERNAL TRAINING RESULTS ===")
    print_metrics(train_metrics)

    # 3. Internal validation evaluation
    start = perf_counter()

    val_scores = model.predict_proba(X_val)[:, 1]

    val_pred = (
        val_scores >= THRESHOLD
    ).astype(int)

    inference_time = perf_counter() - start

    assert np.isfinite(val_scores).all()
    assert ((val_scores >= 0) & (val_scores <= 1)).all()

    val_metrics = evaluate_binary(
        y_val, val_pred
    )

    print("\n=== INTERNAL VALIDATION RESULTS ===")
    print_metrics(val_metrics)

    # 4. Execution time
    inference_us = (
        inference_time / len(X_val) * 1e6
    )

    print("\n=== EXECUTION TIME ===")
    print(f"Training time: {training_time:.6f} s")
    print(f"Inference time: {inference_time:.6f} s")
    print(f"Inference per sample: {inference_us:.6f} us")

    # 5. Learned coefficients
    print("\n=== LEARNED WEIGHTS ===")

    for feature, weight in zip(
        FEATURES, classifier.coef_[0]
    ):
        print(f"{feature:28s}: {weight:+.8f}")

    # 6. Return aggregate results
    return {
        "model": name,
        "feature_columns": FEATURES,
        "standardization": "StandardScaler",
        "solver": "lbfgs",
        "C": 1.0,
        "max_iter": 2000,
        "class_weight": class_weight,
        "random_state": SEED,
        "threshold": THRESHOLD,
        "fit_dataset": "internal_train",
        "n_iter": classifier.n_iter_.tolist(),
        "weights": classifier.coef_[0].tolist(),
        "bias": float(classifier.intercept_[0]),
        "scaler_mean": scaler.mean_.tolist(),
        "scaler_scale": scaler.scale_.tolist(),
        "training_metrics": train_metrics,
        "validation_metrics": val_metrics,
        "training_time_s": training_time,
        "inference_time_s": inference_time,
        "inference_us_per_sample": inference_us,
    }


def main():
    if OUTPUT_PATH.exists():
        raise FileExistsError(
            f"Result already exists: {OUTPUT_PATH}"
        )

    X_train, y_train, X_val, y_val = load_internal_data()

    print("\n=== DATASET INFORMATION ===")
    print("Training shape:", X_train.shape)
    print("Validation shape:", X_val.shape)
    print("Feature count:", len(FEATURES))

    results = []

    for name, class_weight in [
        ("LR Default", None),
        ("LR Balanced", "balanced"),
    ]:
        result = train_and_evaluate(
            name,
            class_weight,
            X_train,
            y_train,
            X_val,
            y_val,
        )

        results.append(result)

    # 7. Compare internal validation results
    comparison = []

    for result in results:
        metrics = result["validation_metrics"]

        comparison.append({
            "model": result["model"],
            "accuracy_pct": 100 * metrics["accuracy"],
            "balanced_accuracy_pct": (
                100 * metrics["balanced_accuracy"]
            ),
            "precision_pct": (
                100 * metrics["precision"]
                if metrics["precision"] is not None
                else np.nan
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
            "macro_f1_pct": 100 * metrics["macro_f1"],
            "training_time_s": result["training_time_s"],
            "inference_us": result["inference_us_per_sample"],
        })

    print("\n=== MODEL COMPARISON ===")

    print(
        pd.DataFrame(comparison)
        .round(4)
        .to_string(index=False)
    )

    # 8. Save settings and aggregate results locally
    with OUTPUT_PATH.open("x", encoding="utf-8") as f:
        json.dump(
            results,
            f,
            indent=4,
            allow_nan=False,
        )

    print("\nSaved:", OUTPUT_PATH)
    print("LOGISTIC REGRESSION TRAINING PASSED")


if __name__ == "__main__":
    main()
