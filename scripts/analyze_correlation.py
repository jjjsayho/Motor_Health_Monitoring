import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

# 1. Load dataset
project_dir = Path(__file__).resolve().parents[1]

df = pd.read_csv(
    project_dir / "local_data" / "combined_features.csv"
)

# 2. Select all 17 signal features
metadata = [
    "file_id",
    "equipment",
    "sensor",
    "label",
    "binary_label",
    "estimated_session",
    "spec_variant"
]

features = df.drop(columns=metadata)

# 3. Check constant features
constant_columns = features.columns[
    features.nunique() <= 1
].tolist()

print("Constant features:", constant_columns)

# 4. Pearson correlation
corr = features.corr(method="pearson")

# 5. Find highly correlated feature pairs
upper = corr.where(
    np.triu(
        np.ones(corr.shape, dtype=bool),
        k=1
    )
)

pairs = upper.stack()

strong_pairs = pairs[
    pairs.abs() >= 0.95
]

strong_pairs = strong_pairs.reindex(
    strong_pairs.abs()
    .sort_values(ascending=False).index
)

print("\n===== Strong Correlations =====")
print(strong_pairs.round(4).to_string())

# 6. Save correlation table
corr.to_csv(
    project_dir / "results" / "tables"
    / "feature_correlation.csv"
)

# 7. Visualize correlation matrix
fig, ax = plt.subplots(figsize=(13, 11))

image = ax.imshow(
    corr,
    cmap="coolwarm",
    vmin=-1,
    vmax=1
)

ax.set_xticks(range(len(corr.columns)))
ax.set_yticks(range(len(corr.columns)))

ax.set_xticklabels(
    corr.columns,
    rotation=90
)

ax.set_yticklabels(corr.columns)

fig.colorbar(image, ax=ax, label="Pearson correlation")

ax.set_title("Feature Correlation Matrix")

plt.tight_layout()

plt.savefig(
    project_dir / "results" / "figures"
    / "feature_correlation.png",
    dpi=300,
    bbox_inches="tight"
)

# 8. Check dominant frequency distribution
print("\n===== Dominant Frequency Counts =====")

print(
    df["dominant_freq"]
    .round(6)
    .value_counts()
    .sort_index()
)

print("\n===== Non-60 Hz File Counts =====")

non_60 = df[
    ~np.isclose(df["dominant_freq"], 60)
]

print(
    non_60.groupby(["equipment", "label"])
    .size()
)

# 9. Check crest factor by phase
print("\n===== Crest Factor Statistics =====")

for phase in ["R", "S", "T"]:

    crest_factor = (
        df[f"peak_{phase}"] / df[f"rms_{phase}"]
    )

    print(f"\n{phase} phase")

    print(
        crest_factor.describe(
            percentiles=[0.5, 0.95, 0.99]
        ).round(4)
    )

plt.show()