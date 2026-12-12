
import argparse
import json
import warnings
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd

from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline

from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
)

from src.feature_extractor import FEATURE_COLUMNS
from src.model_metrics import evaluate_binary

from scripts.train_logistic_regression import (
    load_internal_data,
)

from scripts.select_final_model import (
    calculate_scores,
)

from scripts.analyze_lr_thresholds import (
    LR_RESULT_PATH,
    CONFIG_PATH,
    THRESHOLDS,
    TARGET_RECALL,
    TARGET_FPR,
    calculate_threshold_table,
    select_candidates,
    analyze_model,
    print_comparison,
)


# ============================================================
# 1. Experiment configuration
# ============================================================

FEATURES = list(FEATURE_COLUMNS)

WEIGHT_RATIOS = [2, 4, 6]

OUTPUT_DIR = Path(
    "local_data/model_improvement/experiment_a_weighted"
)

RANDOM_STATE = 42
MAX_ITER = 2000
ALPHA = 1.0


# ============================================================
# 2. Normalize class weights
# ============================================================

def calculate_class_weights(y_train, ratio):

    y = np.asarray(y_train)

    n_normal = int(np.sum(y == 0))
    n_fault = int(np.sum(y == 1))
    n_total = len(y)

    assert n_normal + n_fault == n_total
    assert n_normal > 0
    assert n_fault > 0

    factor = n_total / (
        n_normal + ratio * n_fault
    )

    class_weights = {
        0: float(factor),
        1: float(ratio * factor),
    }

    average_weight = (
        n_normal * class_weights[0]
        + n_fault * class_weights[1]
    ) / n_total

    assert np.isclose(
        average_weight, 1.0
    )

    assert np.isclose(
        class_weights[1] / class_weights[0],
        ratio,
    )

    return class_weights


# ============================================================
# 3. Train a weighted logistic regression model
# ============================================================

def train_weighted_model(X_train, y_train, ratio):

    class_weights = calculate_class_weights(
        y_train, ratio
    )

    pipeline = Pipeline([
        (
            "scaler",
            StandardScaler(),
        ),
        (
            "classifier",
            LogisticRegression(
                solver="lbfgs",
                alpha=ALPHA,
                max_iter=MAX_ITER,
                random_state=RANDOM_STATE,
                class_weight=class_weights,
            ),
        ),
    ])

    start = perf_counter()

    with warnings.catch_warnings():

        warnings.simplefilter(
            "error",
            ConvergenceWarning,
        )

        pipeline.fit(
            X_train, y_train
        )

    training_time = perf_counter() - start

    classifier = pipeline.named_steps[
        "classifier"
    ]

    assert classifier.classes_.tolist() == [0, 1]

    print("\n========================================")
    print("MODEL:", f"LR Weighted {ratio}")
    print("Class weights:", class_weights)
    print("Fault/Normal weight ratio:", ratio)
    print("Training iterations:", classifier.n_iter_)
    print("Training time (s):", round(training_time, 6))

    return pipeline, class_weights, training_time


# ============================================================
# 4. Evaluate a weighted model
# ============================================================

def evaluate_weighted_model(
    pipeline,
    X_val,
    y_val,
    ratio,
    class_weights,
    training_time,
):

    scaler = pipeline.named_steps["scaler"]

    classifier = pipeline.named_steps[
        "classifier"
    ]

    model_name = f"LR Weighted {ratio}"

    # Store model parameters locally for reproducibility
    parameters = {
        "model": model_name,
        "feature_columns": FEATURES,
        "fit_dataset": "internal_train",
        "standardization": "StandardScaler",
        "solver": "lbfgs",
        "alpha": ALPHA,
        "max_iter": MAX_ITER,
        "random_state": RANDOM_STATE,
        "class_weight": class_weights,
        "weight_ratio": ratio,
        "scaler_mean": scaler.mean_.tolist(),
        "scaler_scale": scaler.scale_.tolist(),
        "weights": classifier.coef_[0].tolist(),
        "bias": float(classifier.intercept_[0]),
        "n_iter": classifier.n_iter_.tolist(),
        "training_time_s": float(training_time),
    }

    # Batch inference
    start = perf_counter()

    scores = pipeline.predict_proba(
        X_val
    )[:, 1]

    inference_time = perf_counter() - start

    assert scores.shape == (48959,)
    assert np.isfinite(scores).all()

    # Cross-check direct mathematical inference
    direct_scores = calculate_scores(
        X_val, parameters
    )

    max_score_difference = float(
        np.max(
            np.abs(scores - direct_scores)
        )
    )

    assert np.allclose(
        scores,
        direct_scores,
        rtol=0,
        atol=1e-12,
    )

    print(
        "Direct inference max difference:",
        max_score_difference,
    )

    print("Direct inference check: PASS")

    # Threshold 0.5
    predictions = (
        scores >= 0.5
    ).astype(int)

    default_metrics = evaluate_binary(
        y_val, predictions
    )

    candidates = [{
        "criterion": "default_threshold_05",
        "threshold": 0.5,
        "metrics": default_metrics,
    }]

    # Reuse the previous exact threshold search
    exact_thresholds = np.unique(
        np.concatenate([
            THRESHOLDS,
            scores,
        ])
    )

    table = calculate_threshold_table(
        y_val,
        scores,
        exact_thresholds,
    )

    candidates.extend(
        select_candidates(
            table,
            scores,
            y_val,
        )
    )

    auc = float(
        roc_auc_score(y_val, scores)
    )

    ap = float(
        average_precision_score(y_val, scores)
    )

    target_achieved = any(
        item["metrics"]["fault_recall"] >= TARGET_RECALL
        and
        item["metrics"]["false_positive_rate"] <= TARGET_FPR
        for item in candidates
    )

    print("Threshold candidates:", len(table))
    print("ROC-AUC:", round(auc, 6))
    print("Average Precision:", round(ap, 6))

    print(
        "Inference time (s):",
        round(inference_time, 6),
    )

    print(
        "Inference time per sample (us):",
        round(
            inference_time / len(y_val) * 1e6,
            6,
        ),
    )

    print(
        "Target achieved:",
        target_achieved,
    )

    return {
        "model": model_name,
        "class_weight": class_weights,
        "weight_ratio": ratio,
        "roc_auc": auc,
        "average_precision": ap,
        "target_achieved": target_achieved,
        "training_time_s": float(training_time),
        "inference_time_s": float(inference_time),
        "inference_us_per_sample": float(
            inference_time / len(y_val) * 1e6
        ),
        "direct_score_max_difference": (
            max_score_difference
        ),
        "candidates": candidates,
        "parameters": parameters,
    }


# ============================================================
# 5. Compare all five models
# ============================================================

def compare_models(results):

    rows = []

    for result in results:

        candidate = next(
            item
            for item in result["candidates"]
            if item["criterion"] == "max_recall_fpr_15"
        )

        metrics = candidate["metrics"]

        assert (
            metrics["false_positive_rate"]
            <= TARGET_FPR
        )

        rows.append({
            "model": result["model"],
            "threshold": candidate["threshold"],
            "accuracy_pct": (
                metrics["accuracy"] * 100
            ),
            "BA_pct": (
                metrics["balanced_accuracy"] * 100
            ),
            "Recall_pct": (
                metrics["fault_recall"] * 100
            ),
            "FNR_pct": (
                1 - metrics["fault_recall"]
            ) * 100,
            "FPR_pct": (
                metrics["false_positive_rate"] * 100
            ),
            "Macro_F1_pct": (
                metrics["macro_f1"] * 100
            ),
            "ROC_AUC": result["roc_auc"],
            "AP": result["average_precision"],
            "TP": metrics["tp"],
            "FP": metrics["fp"],
            "FN": metrics["fn"],
            "target_achieved": (
                result["target_achieved"]
            ),
        })

    comparison = pd.DataFrame(rows)

    comparison = comparison.sort_values(
        by=["TP", "FP"],
        ascending=[False, True],
    ).reset_index(drop=True)

    print("\n===== FPR <= 15% MODEL COMPARISON =====")

    print(
        comparison.round(6).to_string(
            index=False
        )
    )

    best = comparison.iloc[0]

    print("\n===== BEST RECALL CANDIDATE =====")

    print("Model:", best["model"])
    print("Threshold (full precision):", best["threshold"])
    print("Recall (%):", best["Recall_pct"])
    print("FPR (%):", best["FPR_pct"])
    print("Balanced Accuracy (%):", best["BA_pct"])

    print(
        "Research target achieved:",
        best["target_achieved"],
    )

    return comparison


# ============================================================
# 6. Save results without overwriting
# ============================================================

def save_results(
    results,
    comparison,
    all_candidates,
):

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=False,
    )

    comparison.to_csv(
        OUTPUT_DIR / "weighted_lr_comparison.csv",
        index=False,
    )

    all_candidates.to_csv(
        OUTPUT_DIR / "weighted_lr_candidates.csv",
        index=False,
    )

    summary = {
        "experiment": "A_weighted",
        "fit_dataset": "internal_train",
        "evaluation_dataset": "internal_validation",
        "training_samples": 204533,
        "validation_samples": 48959,
        "weight_ratios": WEIGHT_RATIOS,
        "weight_normalization": "mean_sample_weight_1",
        "target_recall": TARGET_RECALL,
        "target_fpr": TARGET_FPR,
        "models": [
            {
                key: value
                for key, value in result.items()
                if key not in ("grid", "roc", "pr")
            }
            for result in results
        ],
    }

    with (
        OUTPUT_DIR / "weighted_lr_summary.json"
    ).open("x", encoding="utf-8") as f:

        json.dump(
            summary,
            f,
            indent=4,
            allow_nan=False,
        )

    print("\nResults saved:", OUTPUT_DIR)


# ============================================================
# 7. Main execution
# ============================================================

def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--save",
        action="store_true",
        help="Save weighted LR experiment results",
    )

    args = parser.parse_args()

    if args.save and OUTPUT_DIR.exists():

        raise FileExistsError(
            f"Output already exists: {OUTPUT_DIR}"
        )

    print(
        "===== EXPERIMENT A: WEIGHTED LOGISTIC REGRESSION ====="
    )

    X_train, y_train, X_val, y_val = (
        load_internal_data()
    )

    assert X_train.shape == (204533, 17)
    assert X_val.shape == (48959, 17)

    assert X_train.columns.tolist() == FEATURES
    assert X_val.columns.tolist() == FEATURES

    print("Training samples:", len(X_train))
    print("Validation samples:", len(X_val))

    # Reuse previously fitted LR models
    with LR_RESULT_PATH.open(
        "r", encoding="utf-8"
    ) as f:

        existing_models = json.load(f)

    with CONFIG_PATH.open(
        "r", encoding="utf-8"
    ) as f:

        config = json.load(f)

    assert len(existing_models) == 2

    results = []

    print("\n===== EXISTING LR MODELS =====")

    for model in existing_models:

        assert model["fit_dataset"] == "internal_train"

        result = analyze_model(
            model,
            X_val,
            y_val,
            config,
        )

        results.append(result)

    # Train only three new weighted models
    print("\n===== NEW WEIGHTED LR MODELS =====")

    for ratio in WEIGHT_RATIOS:

        pipeline, weights, training_time = (
            train_weighted_model(
                X_train,
                y_train,
                ratio,
            )
        )

        result = evaluate_weighted_model(
            pipeline,
            X_val,
            y_val,
            ratio,
            weights,
            training_time,
        )

        results.append(result)

    assert len(results) == 5

    # Compare all threshold selection criteria
    all_candidates = print_comparison(
        results
    )

    # Rank models by maximum recall under FPR <= 15%
    comparison = compare_models(
        results
    )

    if args.save:

        save_results(
            results,
            comparison,
            all_candidates,
        )

    else:

        print(
            "\nResults not saved. Existing files unchanged."
        )

    print("\nWEIGHTED LR EXPERIMENT PASSED")


if __name__ == "__main__":
    main()
