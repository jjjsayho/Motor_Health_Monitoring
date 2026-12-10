
import numpy as np
from sklearn.metrics import confusion_matrix


def safe_divide(numerator, denominator):
    """Return None when the metric is undefined."""
    if denominator == 0:
        return None

    return float(numerator / denominator)


def evaluate_binary(y_true, y_pred):
    """Evaluate binary classification: normal=0, fault=1."""

    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)

    # 1. Validate inputs
    if y_true.ndim != 1 or y_pred.ndim != 1:
        raise ValueError("Labels must be one-dimensional.")

    if len(y_true) != len(y_pred):
        raise ValueError("Label lengths must match.")

    if len(y_true) == 0:
        raise ValueError("Empty evaluation dataset.")

    if not np.isin(y_true, [0, 1]).all():
        raise ValueError("Invalid true labels.")

    if not np.isin(y_pred, [0, 1]).all():
        raise ValueError("Invalid predicted labels.")

    # 2. Confusion matrix
    cm = confusion_matrix(
        y_true,
        y_pred,
        labels=[0, 1],
    )

    tn, fp, fn, tp = map(int, cm.ravel())

    # 3. Basic evaluation metrics
    accuracy = safe_divide(
        tp + tn, tp + tn + fp + fn
    )

    precision = safe_divide(tp, tp + fp)
    fault_recall = safe_divide(tp, tp + fn)
    specificity = safe_divide(tn, tn + fp)
    fpr = safe_divide(fp, fp + tn)

    # 4. Metrics requiring both actual classes
    if (tn + fp > 0) and (tp + fn > 0):
        balanced_accuracy = (
            fault_recall + specificity
        ) / 2

        f1_normal = safe_divide(
            2 * tn, 2 * tn + fp + fn
        )

        f1_fault = safe_divide(
            2 * tp, 2 * tp + fp + fn
        )

        macro_f1 = (f1_normal + f1_fault) / 2

    else:
        balanced_accuracy = None
        macro_f1 = None

    # 5. Return evaluation results
    return {
        "n_samples": len(y_true),
        "normal_support": tn + fp,
        "fault_support": tp + fn,
        "accuracy": accuracy,
        "balanced_accuracy": balanced_accuracy,
        "precision": precision,
        "fault_recall": fault_recall,
        "specificity": specificity,
        "false_positive_rate": fpr,
        "macro_f1": macro_f1,
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "tp": tp,
        "confusion_matrix": cm.tolist(),
    }


def print_metrics(metrics):
    """Print evaluation results as percentages."""

    print("\n=== CLASSIFICATION METRICS ===")
    print("Total samples:", metrics["n_samples"])
    print("Normal support:", metrics["normal_support"])
    print("Fault support:", metrics["fault_support"])

    metric_names = [
        "accuracy",
        "balanced_accuracy",
        "precision",
        "fault_recall",
        "specificity",
        "false_positive_rate",
        "macro_f1",
    ]

    for name in metric_names:
        value = metrics[name]

        if value is None:
            print(f"{name:22s}: N/A")
        else:
            print(f"{name:22s}: {100 * value:.4f}%")

    print("\n=== CONFUSION MATRIX ===")
    print("Rows: Actual / Columns: Predicted")
    print("             Normal     Fault")
    print(
        f"Normal     {metrics['tn']:8d}"
        f"  {metrics['fp']:8d}"
    )
    print(
        f"Fault      {metrics['fn']:8d}"
        f"  {metrics['tp']:8d}"
    )


def self_test():
    # Test 1: Normal binary classification
    y_true = [0, 0, 0, 0, 1, 1, 1, 1, 1, 1]
    y_pred = [0, 0, 0, 1, 0, 0, 1, 1, 1, 1]

    metrics = evaluate_binary(y_true, y_pred)

    assert metrics["confusion_matrix"] == [[3, 1], [2, 4]]
    assert np.isclose(metrics["accuracy"], 0.7)
    assert np.isclose(metrics["precision"], 0.8)
    assert np.isclose(metrics["fault_recall"], 4 / 6)
    assert np.isclose(metrics["specificity"], 0.75)
    assert np.isclose(metrics["false_positive_rate"], 0.25)

    assert np.isclose(
        metrics["balanced_accuracy"],
        (4 / 6 + 0.75) / 2,
    )

    assert np.isclose(
        metrics["macro_f1"],
        (6 / 9 + 8 / 11) / 2,
    )

    print("=== TEST 1: BINARY CLASSIFICATION ===")
    print_metrics(metrics)

    # Test 2: Fault-only evaluation
    print("\n=== TEST 2: FAULT-ONLY DATA ===")

    metrics = evaluate_binary(
        [1, 1, 1, 1],
        [1, 1, 1, 0],
    )

    assert metrics["specificity"] is None
    assert metrics["false_positive_rate"] is None
    assert metrics["balanced_accuracy"] is None
    assert metrics["macro_f1"] is None
    assert np.isclose(metrics["fault_recall"], 0.75)

    print_metrics(metrics)

    # Test 3: Predict everything as normal
    print("\n=== TEST 3: ALL-NORMAL PREDICTION ===")

    metrics = evaluate_binary(
        [0, 0, 0, 1],
        [0, 0, 0, 0],
    )

    assert metrics["precision"] is None
    assert metrics["fault_recall"] == 0.0
    assert metrics["specificity"] == 1.0
    assert metrics["balanced_accuracy"] == 0.5

    print_metrics(metrics)

    print("\nMODEL METRICS TEST PASSED")


if __name__ == "__main__":
    self_test()
