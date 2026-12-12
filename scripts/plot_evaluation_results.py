from pathlib import Path

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parent.parent
RESULT_DIR = ROOT / "results" / "formal_evaluation"
FIGURE_DIR = RESULT_DIR / "figures"

MODEL_KEYS = ["rms", "lr_ba", "lr_recall"]
MODEL_NAMES = ["RMS Baseline", "LR - BA", "LR - Recall"]
COLORS = ["#94A3B8", "#2563EB", "#0D9488"]

main = pd.read_csv(RESULT_DIR / "main_metrics.csv")
supplementary = pd.read_csv(
    RESULT_DIR / "supplementary_metrics.csv"
)

strict = supplementary.loc[
    supplementary["dataset"].eq(
        "main_val_no_common_no_sample"
    )
]

main = main.set_index("model_key").loc[MODEL_KEYS]
strict = strict.set_index("model_key").loc[MODEL_KEYS]

assert main["n_samples"].eq(29741).all()
assert strict["n_samples"].eq(22972).all()

FIGURE_DIR.mkdir(parents=True, exist_ok=True)

targets = [
    FIGURE_DIR / "main_performance_comparison.png",
    FIGURE_DIR / "main_confusion_matrices.png",
]

for path in targets:
    if path.exists():
        raise FileExistsError(path)


def save_figure(fig, path):
    with path.open("xb") as f:
        fig.savefig(
            f,
            format="png",
            dpi=300,
            bbox_inches="tight",
            facecolor="white",
        )

    plt.close(fig)
    print("[SAVED]", path.relative_to(ROOT))


# Figure 1: Model performance comparison

metrics = [
    "balanced_accuracy",
    "fault_recall",
    "false_positive_rate",
]

labels = [
    "Balanced\nAccuracy",
    "Fault\nRecall",
    "False Positive\nRate",
]

fig, axes = plt.subplots(
    1, 2,
    figsize=(13, 5),
    sharey=True,
)

x = np.arange(len(metrics))
width = 0.24

for ax, frame, title in [
    (axes[0], main, "Official Validation (n=29,741)"),
    (axes[1], strict, "Both Exclusions (n=22,972)"),
]:
    for i, key in enumerate(MODEL_KEYS):
        values = (
            frame.loc[key, metrics]
            .to_numpy(dtype=float) * 100
        )

        bars = ax.bar(
            x + (i - 1) * width,
            values,
            width,
            color=COLORS[i],
            label=MODEL_NAMES[i],
        )

        ax.bar_label(
            bars,
            fmt="%.1f",
            padding=3,
            fontsize=8,
        )

    ax.set_title(title, fontweight="bold")
    ax.set_xticks(x, labels)
    ax.set_ylim(0, 105)
    ax.grid(axis="y", alpha=0.2)
    ax.set_axisbelow(True)

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

axes[0].set_ylabel("Performance (%)")

handles, names = axes[0].get_legend_handles_labels()

fig.legend(
    handles,
    names,
    loc="upper center",
    ncol=3,
    frameon=False,
    bbox_to_anchor=(0.5, 0.93),
)

fig.suptitle(
    "Motor Fault Diagnosis - Model Performance",
    fontsize=16,
    fontweight="bold",
)

fig.text(
    0.5, 0.015,
    "Higher BA and Recall are better; lower FPR is better.",
    ha="center",
    fontsize=10,
)

fig.tight_layout(rect=[0, 0.06, 1, 0.84])

save_figure(fig, targets[0])


# Figure 2: Confusion matrices

fig, axes = plt.subplots(
    1, 3,
    figsize=(12, 4.5),
)

for ax, key, name in zip(
    axes, MODEL_KEYS, MODEL_NAMES
):
    row = main.loc[key]

    cm = np.array([
        [row["tn"], row["fp"]],
        [row["fn"], row["tp"]],
    ], dtype=int)

    assert cm.sum() == 29741

    normalized = (
        cm / cm.sum(axis=1, keepdims=True)
    )

    ax.imshow(
        normalized,
        cmap="Blues",
        vmin=0,
        vmax=1,
    )

    for i in range(2):
        for j in range(2):
            rate = normalized[i, j]

            ax.text(
                j, i,
                f"{cm[i, j]:,}\n({rate * 100:.1f}%)",
                ha="center",
                va="center",
                fontsize=12,
                fontweight="bold",
                color="white" if rate > 0.55 else "black",
            )

    ax.set_xticks([0, 1], ["Normal", "Fault"])
    ax.set_yticks([0, 1], ["Normal", "Fault"])
    ax.set_xlabel("Predicted")
    ax.set_title(name, fontweight="bold")

axes[0].set_ylabel("Actual")

fig.suptitle(
    "Confusion Matrices - Official Validation",
    fontsize=16,
    fontweight="bold",
)

fig.tight_layout(rect=[0, 0, 1, 0.90])

save_figure(fig, targets[1])

print("\nEVALUATION FIGURES CREATED")
