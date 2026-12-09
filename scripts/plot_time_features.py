import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

# 1. Load session-level features
project_dir = Path(__file__).resolve().parents[1]

df = pd.read_csv(
    project_dir / "local_data" / "session_features.csv"
)

# 2. Equipment information
equipment_info = {
    "A001": "Misalignment",
    "A002": "Imbalance",
    "A003": "Bearing",
    "A004": "Loose belt"
}

# 3. Create subplots
fig, axes = plt.subplots(
    2, 2,
    figsize=(12, 9)
)

# 4. Plot each equipment
for ax, (equipment, fault_name) in zip(
    axes.flat, equipment_info.items()
):

    subset = df[df["equipment"] == equipment]

    normal = subset[subset["label"] == "normal"]
    fault = subset[subset["label"] != "normal"]

    # Normal sessions
    ax.scatter(
        normal["mean_rms"],
        normal["rms_deviation"],
        color="royalblue",
        alpha=0.65,
        s=30,
        label=f"Normal (n={len(normal)})"
    )

    # Fault sessions
    ax.scatter(
        fault["mean_rms"],
        fault["rms_deviation"],
        color="darkorange",
        alpha=0.65,
        s=30,
        label=f"Fault (n={len(fault)})"
    )

    ax.set_title(f"{equipment} - {fault_name}")
    ax.set_xlabel("Mean RMS (recorded scale)")
    ax.set_ylabel("RMS deviation (%)")

    ax.legend()
    ax.grid(True, alpha=0.3)

# A001 zoomed inset
subset = df[df["equipment"] == "A001"]

normal = subset[subset["label"] == "normal"]
fault = subset[subset["label"] != "normal"]

ax_inset = axes[0, 0].inset_axes(
    [0.46, 0.35, 0.50, 0.40]
)

ax_inset.scatter(
    normal["mean_rms"],
    normal["rms_deviation"],
    color="royalblue",
    alpha=0.65,
    s=15
)

ax_inset.scatter(
    fault["mean_rms"],
    fault["rms_deviation"],
    color="darkorange",
    alpha=0.65,
    s=15
)

ax_inset.set_xlim(2.2, 2.45)
ax_inset.set_ylim(5, 14)

ax_inset.set_title("Zoomed view", fontsize=9)
ax_inset.tick_params(labelsize=8)
ax_inset.grid(True, alpha=0.3)

axes[0, 0].indicate_inset_zoom(
    ax_inset,
    edgecolor="gray"
)

# 5. Overall title
fig.suptitle(
    "Motor Condition Comparison",
    fontsize=16
)

fig.tight_layout(rect=[0, 0, 1, 0.96])

# 6. Save figure
output_dir = project_dir / "results" / "figures"

output_dir.mkdir(parents=True, exist_ok=True)

fig.savefig(
    output_dir / "time_feature_scatter.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()