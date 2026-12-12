
import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from sklearn.metrics import (
    roc_curve,
    roc_auc_score,
    precision_recall_curve,
    average_precision_score,
)

from src.model_metrics import evaluate_binary

from scripts.train_logistic_regression import (
    load_internal_data,
)

from scripts.select_final_model import (
    calculate_scores,
)


# ============================================================
# 1. Experiment configuration
# ============================================================

DATA_DIR = Path("local_data/full_2p2kw")

LR_RESULT_PATH = (
    DATA_DIR / "logistic_regression_result.json"
)

CONFIG_PATH = (
    DATA_DIR / "selected_model_config.json"
)

OUTPUT_DIR = Path(
    "local_data/model_improvement/experiment_a"
)

THRESHOLDS = np.arange(1001) / 1000

FPR_LIMITS = [0.10, 0.15, 0.20]

TARGET_RECALL = 0.85
TARGET_FPR = 0.15


# ============================================================
# 2. Reproduce previous results
# ============================================================

def verify_previous_results(model, scores, y_val, config):

    # Reproduce the original threshold (0.5)
    original_threshold = model["threshold"]

    pred = (scores >= original_threshold).astype(int)

    metrics = evaluate_binary(y_val, pred)

    assert (
        metrics["confusion_matrix"]
        == model["validation_metrics"]["confusion_matrix"]
    ), "Original confusion matrix mismatch"

    # Reproduce the previously optimized threshold
    previous = next(
        item
        for item in config["candidate_results"]
        if item["model"] == model["model"]
    )

    threshold = previous["threshold"]

    pred = (scores >= threshold).astype(int)

    metrics = evaluate_binary(y_val, pred)

    assert (
        metrics["confusion_matrix"]
        == previous["metrics"]["confusion_matrix"]
    ), "Optimized confusion matrix mismatch"

    print("Original threshold check: PASS")
    print("Optimized threshold check: PASS")

    return {
        "criterion": "previous_threshold",
        "threshold": float(threshold),
        "metrics": metrics,
    }


# ============================================================
# 3. Efficient threshold analysis
# ============================================================

def calculate_threshold_table(y_true, scores, thresholds):

    y = np.asarray(y_true)
    scores = np.asarray(scores, dtype=float)
    thresholds = np.asarray(thresholds, dtype=float)

    assert y.shape == scores.shape
    assert set(np.unique(y)) == {0, 1}
    assert np.isfinite(scores).all()
    assert np.all((scores >= 0) & (scores <= 1))

    # Sort scores separately for each true class
    normal_scores = np.sort(scores[y == 0])
    fault_scores = np.sort(scores[y == 1])

    n_normal = len(normal_scores)
    n_fault = len(fault_scores)

    # Scores below the threshold are predicted as normal
    tn = np.searchsorted(
        normal_scores, thresholds, side="left"
    )

    fn = np.searchsorted(
        fault_scores, thresholds, side="left"
    )

    fp = n_normal - tn
    tp = n_fault - fn

    recall = tp / n_fault
    fnr = fn / n_fault

    specificity = tn / n_normal
    fpr = fp / n_normal

    accuracy = (tp + tn) / (n_normal + n_fault)

    balanced_accuracy = (
        recall + specificity
    ) / 2

    precision = np.divide(
        tp,
        tp + fp,
        out=np.full(len(thresholds), np.nan),
        where=(tp + fp) != 0,
    )

    f1_fault = (
        2 * tp / (2 * tp + fp + fn)
    )

    f1_normal = (
        2 * tn / (2 * tn + fp + fn)
    )

    macro_f1 = (f1_fault + f1_normal) / 2

    return pd.DataFrame({
        "threshold": thresholds,
        "accuracy": accuracy,
        "balanced_accuracy": balanced_accuracy,
        "precision": precision,
        "fault_recall": recall,
        "false_negative_rate": fnr,
        "specificity": specificity,
        "false_positive_rate": fpr,
        "macro_f1": macro_f1,
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "tp": tp,
        "distance_from_half": np.abs(
            thresholds - 0.5
        ),
        "ba_rank": (
            tp * n_normal + tn * n_fault
        ),
    })


# ============================================================
# 4. Verify selected candidates using existing metrics
# ============================================================

def verify_candidate(row, criterion, scores, y_val):

    threshold = float(row["threshold"])

    predictions = (
        scores >= threshold
    ).astype(int)

    metrics = evaluate_binary(
        y_val, predictions
    )

    for key in ("tn", "fp", "fn", "tp"):

        assert (
            metrics[key] == int(row[key])
        ), f"Metric mismatch: {key}"

    for key in (
        "accuracy",
        "balanced_accuracy",
        "fault_recall",
        "specificity",
        "false_positive_rate",
        "macro_f1",
    ):

        assert np.isclose(
            metrics[key],
            row[key],
            rtol=0,
            atol=1e-12,
        ), f"Metric mismatch: {key}"

    return {
        "criterion": criterion,
        "threshold": threshold,
        "metrics": metrics,
    }


# ============================================================
# 5. Threshold selection
# ============================================================

def select_candidates(table, scores, y_val):

    candidates = []

    # Maximum Balanced Accuracy
    best_ba = table.sort_values(
        by=[
            "ba_rank",
            "tp",
            "distance_from_half",
            "threshold",
        ],
        ascending=[False, False, True, False],
    ).iloc[0]

    candidates.append(
        verify_candidate(
            best_ba,
            "maximum_balanced_accuracy",
            scores,
            y_val,
        )
    )

    # Maximum recall under each FPR constraint
    n_normal = int(np.sum(np.asarray(y_val) == 0))

    for limit in FPR_LIMITS:

        max_fp = int(
            np.floor(limit * n_normal)
        )

        eligible = table.loc[
            table["fp"] <= max_fp
        ]

        if eligible.empty:
            continue

        best = eligible.sort_values(
            by=[
                "tp",
                "fp",
                "distance_from_half",
                "threshold",
            ],
            ascending=[False, True, True, False],
        ).iloc[0]

        candidates.append(
            verify_candidate(
                best,
                f"max_recall_fpr_{int(limit * 100)}",
                scores,
                y_val,
            )
        )

    # Minimum FPR while achieving target recall
    n_fault = int(np.sum(np.asarray(y_val) == 1))

    min_tp = int(
        np.ceil(TARGET_RECALL * n_fault)
    )

    eligible = table.loc[
        table["tp"] >= min_tp
    ]

    if not eligible.empty:

        best = eligible.sort_values(
            by=[
                "fp",
                "tp",
                "distance_from_half",
                "threshold",
            ],
            ascending=[True, False, True, False],
        ).iloc[0]

        candidates.append(
            verify_candidate(
                best,
                "min_fpr_recall_85",
                scores,
                y_val,
            )
        )

    return candidates


# ============================================================
# 6. Analyze one logistic regression model
# ============================================================

def analyze_model(model, X_val, y_val, config):

    print("\n========================================")
    print("MODEL:", model["model"])
    print("Class weight:", model["class_weight"])
    print("Fit dataset:", model["fit_dataset"])

    assert (
        model["training_metrics"]["n_samples"]
        == 204533
    )

    assert (
        model["validation_metrics"]["n_samples"]
        == 48959
    )

    scores = calculate_scores(
        X_val, model
    )

    previous = verify_previous_results(
        model, scores, y_val, config
    )

    # Fixed grid for plotting and comparison
    grid = calculate_threshold_table(
        y_val, scores, THRESHOLDS
    )

    # Exact score thresholds plus fixed grid
    exact_thresholds = np.unique(
        np.concatenate([
            THRESHOLDS,
            scores,
        ])
    )

    exact = calculate_threshold_table(
        y_val,
        scores,
        exact_thresholds,
    )

    print("Grid thresholds:", len(grid))
    print("Total threshold candidates:", len(exact))

    candidates = [previous]

    candidates.extend(
        select_candidates(
            exact, scores, y_val
        )
    )

    # Threshold-independent metrics
    auc = float(
        roc_auc_score(y_val, scores)
    )

    ap = float(
        average_precision_score(y_val, scores)
    )

    fpr, tpr, _ = roc_curve(
        y_val,
        scores,
        drop_intermediate=False,
    )

    precision, recall, _ = precision_recall_curve(
        y_val, scores
    )

    print("ROC-AUC:", round(auc, 6))
    print("Average Precision:", round(ap, 6))

    target_achieved = any(
        item["metrics"]["fault_recall"] >= TARGET_RECALL
        and
        item["metrics"]["false_positive_rate"] <= TARGET_FPR
        for item in candidates
    )

    print(
        "Target Recall >= 85%, FPR <= 15%:",
        "ACHIEVED" if target_achieved else "NOT ACHIEVED"
    )

    grid.insert(
        0, "model", model["model"]
    )

    return {
        "model": model["model"],
        "class_weight": model["class_weight"],
        "roc_auc": auc,
        "average_precision": ap,
        "target_achieved": target_achieved,
        "candidates": candidates,
        "grid": grid,
        "roc": (fpr, tpr),
        "pr": (recall, precision),
    }


# ============================================================
# 7. Print model comparison
# ============================================================

def print_comparison(results):

    rows = []

    for result in results:

        for candidate in result["candidates"]:

            metrics = candidate["metrics"]

            rows.append({
                "model": result["model"],
                "criterion": candidate["criterion"],
                "threshold": candidate["threshold"],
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
                "FN": metrics["fn"],
                "FP": metrics["fp"],
            })

    comparison = pd.DataFrame(rows)

    print("\n===== THRESHOLD COMPARISON =====")

    print(
        comparison.round(4).to_string(
            index=False
        )
    )

    return comparison


# ============================================================
# 8. Plot ROC, PR and threshold trade-off
# ============================================================

def save_figures(results):

    # ROC curve
    fig, ax = plt.subplots(figsize=(8, 6))

    for result in results:

        fpr, tpr = result["roc"]

        ax.plot(
            fpr,
            tpr,
            label=(
                f'{result["model"]} '
                f'(AUC={result["roc_auc"]:.4f})'
            ),
        )

        previous = result["candidates"][0]["metrics"]

        ax.scatter(
            previous["false_positive_rate"],
            previous["fault_recall"],
            s=45,
        )

    ax.plot(
        [0, 1], [0, 1],
        linestyle="--",
        color="gray",
        label="Random classifier",
    )

    ax.axvline(
        TARGET_FPR,
        linestyle=":",
        color="gray",
    )

    ax.axhline(
        TARGET_RECALL,
        linestyle=":",
        color="gray",
    )

    ax.set(
        xlabel="False Positive Rate",
        ylabel="True Positive Rate (Recall)",
        title="ROC Curve - Logistic Regression",
        xlim=(0, 1),
        ylim=(0, 1.02),
    )

    ax.legend()
    ax.grid(alpha=0.3)

    fig.tight_layout()
    fig.savefig(
        OUTPUT_DIR / "lr_roc_curve.png",
        dpi=150,
    )
    plt.close(fig)

    # Precision-Recall curve
    fig, ax = plt.subplots(figsize=(8, 6))

    for result in results:

        recall, precision = result["pr"]

        ax.plot(
            recall,
            precision,
            label=(
                f'{result["model"]} '
                f'(AP={result["average_precision"]:.4f})'
            ),
        )

    ax.axhline(
        11864 / 48959,
        linestyle="--",
        color="gray",
        label="Fault prevalence",
    )

    ax.set(
        xlabel="Recall",
        ylabel="Precision",
        title="Precision-Recall Curve",
        xlim=(0, 1),
        ylim=(0, 1.02),
    )

    ax.legend()
    ax.grid(alpha=0.3)

    fig.tight_layout()
    fig.savefig(
        OUTPUT_DIR / "lr_pr_curve.png",
        dpi=150,
    )
    plt.close(fig)

    # Threshold trade-off
    fig, axes = plt.subplots(
        len(results),
        1,
        figsize=(9, 8),
        sharex=True,
    )

    for ax, result in zip(
        np.atleast_1d(axes), results
    ):

        grid = result["grid"]

        ax.plot(
            grid["threshold"],
            grid["fault_recall"],
            label="Recall",
        )

        ax.plot(
            grid["threshold"],
            grid["false_positive_rate"],
            label="FPR",
        )

        ax.plot(
            grid["threshold"],
            grid["balanced_accuracy"],
            label="Balanced Accuracy",
        )

        ax.axhline(
            TARGET_RECALL,
            linestyle=":",
            color="gray",
        )

        ax.axhline(
            TARGET_FPR,
            linestyle=":",
            color="gray",
        )

        ax.axvline(
            result["candidates"][0]["threshold"],
            linestyle="--",
            color="gray",
            label="Previous threshold",
        )

        ax.set_title(result["model"])
        ax.set_ylabel("Metric")
        ax.set_ylim(0, 1.02)
        ax.grid(alpha=0.3)
        ax.legend()

    axes[-1].set_xlabel("Classification Threshold")

    fig.tight_layout()
    fig.savefig(
        OUTPUT_DIR / "lr_threshold_tradeoff.png",
        dpi=150,
    )
    plt.close(fig)


# ============================================================
# 9. Save results without overwriting
# ============================================================

def save_results(results, comparison):

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=False,
    )

    grid = pd.concat(
        [result["grid"] for result in results],
        ignore_index=True,
    )

    grid = grid.drop(
        columns=["distance_from_half", "ba_rank"]
    )

    grid.to_csv(
        OUTPUT_DIR / "lr_threshold_comparison.csv",
        index=False,
    )

    comparison.to_csv(
        OUTPUT_DIR / "lr_selected_candidates.csv",
        index=False,
    )

    summary = {
        "experiment": "A",
        "evaluation_dataset": "internal_validation",
        "training_samples": 204533,
        "validation_samples": 48959,
        "normal_support": 37095,
        "fault_support": 11864,
        "target_recall": TARGET_RECALL,
        "target_fpr": TARGET_FPR,
        "fpr_limits": FPR_LIMITS,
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
        OUTPUT_DIR / "lr_threshold_summary.json"
    ).open("x", encoding="utf-8") as f:

        json.dump(
            summary,
            f,
            indent=4,
            allow_nan=False,
        )

    save_figures(results)

    print("\nResults saved:", OUTPUT_DIR)


# ============================================================
# 10. Main execution
# ============================================================

def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--save",
        action="store_true",
        help="Save experiment results and figures",
    )

    args = parser.parse_args()

    if args.save and OUTPUT_DIR.exists():
        raise FileExistsError(
            f"Output directory already exists: {OUTPUT_DIR}"
        )

    print("===== EXPERIMENT A: LR THRESHOLD ANALYSIS =====")

    # Reuse the fixed internal data split
    X_train, y_train, X_val, y_val = load_internal_data()

    assert X_train.shape == (204533, 17)
    assert X_val.shape == (48959, 17)

    assert y_val.value_counts().to_dict() == {
        0: 37095,
        1: 11864,
    }

    del X_train, y_train

    with LR_RESULT_PATH.open(
        "r", encoding="utf-8"
    ) as f:

        models = json.load(f)

    with CONFIG_PATH.open(
        "r", encoding="utf-8"
    ) as f:

        config = json.load(f)

    assert len(models) == 2

    assert (
        config["selection_dataset"]
        == "internal_validation"
    )

    assert config["class_weight"] == "balanced"
    assert config["threshold"] == 0.58

    results = []

    for model in models:

        result = analyze_model(
            model,
            X_val,
            y_val,
            config,
        )

        results.append(result)

    comparison = print_comparison(results)

    print("\n===== THRESHOLD ANALYSIS SUMMARY =====")

    for result in results:

        print(
            result["model"],
            "| ROC-AUC:",
            round(result["roc_auc"], 6),
            "| AP:",
            round(result["average_precision"], 6),
            "| Target achieved:",
            result["target_achieved"],
        )

    if args.save:

        save_results(results, comparison)

    else:

        print("\nRead-only mode: results not saved.")

    print("\nLR THRESHOLD ANALYSIS PASSED")


if __name__ == "__main__":
    main()
