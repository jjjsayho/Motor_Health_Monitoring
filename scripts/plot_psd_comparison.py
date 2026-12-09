import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

from src.data_loader import load_waveform
from src.frequency_features import calculate_psd

# 1. Set paths
project_dir = Path(__file__).resolve().parents[1]

data_root = (
    project_dir.parent
    / "2020-02-125.기계시설물고장예지_sample"
)

inventory_path = (
    project_dir.parent
    / "Motor_Data_Validation"
    / "Motor_Data_Followup"
    / "motor_followup_results"
    / "motor_primary_current_2p2kw_local.csv"
)

# 2. Select A002 dataset
inventory = pd.read_csv(inventory_path)

subset = inventory[
    (inventory["equipment"] == "A002")
    & (inventory["sensor"] == "S002")
    & (inventory["spec_variant"] == "V003")
].copy()

if len(subset) != 481:
    raise ValueError("Invalid A002 file count")

# 3. Calculate mean PSD for each file
records = []

for row in subset.itertuples(index=False):

    waveform = load_waveform(
        data_root / row.relative_path
    )

    phase_psds = []

    for phase in ["R", "S", "T"]:

        freq, psd = calculate_psd(
            waveform[phase].to_numpy(),
            fs=2000
        )

        phase_psds.append(psd)

    mean_psd = np.mean(phase_psds, axis=0)

    records.append(mean_psd)

# 4. Create PSD dataframe
psd_df = pd.DataFrame(
    records,
    columns=freq
)

psd_df["label"] = subset["label"].to_numpy()

psd_df["estimated_session"] = (
    subset["estimated_session"].to_numpy()
)

# 5. Calculate session-level median PSD
session_psd = psd_df.groupby(
    ["label", "estimated_session"]
).median()

print("===== PSD Session Counts =====")

print(
    session_psd.groupby(level="label").size()
)

# 6. Plot median and IQR
fig, ax = plt.subplots(figsize=(12, 6))

for label, color, name in [
    ("normal", "royalblue", "Normal"),
    ("imbalance", "darkorange", "Imbalance")
]:

    values = session_psd.xs(
        label, level="label"
    ).to_numpy()

    median = np.median(values, axis=0)

    q1 = np.percentile(values, 25, axis=0)
    q3 = np.percentile(values, 75, axis=0)

    ax.semilogy(
        freq,
        np.maximum(median, 1e-16),
        color=color,
        linewidth=1.5,
        label=f"{name} (n={len(values)})"
    )

    ax.fill_between(
        freq,
        np.maximum(q1, 1e-16),
        np.maximum(q3, 1e-16),
        color=color,
        alpha=0.15
    )

# 7. Mark fundamental and harmonic frequencies
for harmonic in [60, 180, 300, 420, 540]:

    ax.axvline(
        harmonic,
        color="gray",
        linestyle="--",
        linewidth=0.8,
        alpha=0.5
    )

# 8. Figure settings
ax.set_title(
    "A002 - Normal vs. Imbalance PSD"
)

ax.set_xlabel("Frequency (Hz)")
ax.set_ylabel("PSD (recorded scale²/Hz)")

ax.set_xlim(0, 1000)

ax.legend()
ax.grid(True, alpha=0.25)

fig.tight_layout()

# 9. Save figure
output_dir = project_dir / "results" / "figures"

output_dir.mkdir(parents=True, exist_ok=True)

fig.savefig(
    output_dir / "A002_psd_comparison.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()