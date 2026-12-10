
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit


DATA_PATH = Path(
    "local_data/full_2p2kw/full_learning_dataset.csv"
)

OUTPUT_PATH = Path(
    "local_data/full_2p2kw/internal_split_reference.csv"
)

SEED = 42
VAL_RATIO = 0.2
N_CANDIDATES = 128


def main():
    # 1. Load metadata for splitting
    columns = [
        "main_train",
        "train_group",
        "signal_hash",
        "equipment",
        "sensor",
        "label",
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

    train_df = df.loc[df["main_train"] == True].copy()

    assert len(train_df) == 253492
    assert train_df["train_group"].nunique() == 10904
    assert train_df[columns].notna().all().all()

    # 2. Count files by group, equipment, sensor and label
    group_counts = pd.crosstab(
        train_df["train_group"],
        [
            train_df["equipment"],
            train_df["sensor"],
            train_df["label"],
        ],
    )

    counts = group_counts.to_numpy()
    totals = counts.sum(axis=0)

    assert totals.sum() == len(train_df)

    # 3. Generate candidate group splits
    splitter = GroupShuffleSplit(
        n_splits=N_CANDIDATES,
        test_size=VAL_RATIO,
        random_state=SEED,
    )

    best_score = float("inf")
    best_split = None
    valid_candidates = 0

    for train_idx, val_idx in splitter.split(
        group_counts,
        groups=group_counts.index,
    ):
        val_counts = counts[val_idx].sum(axis=0)
        train_counts = totals - val_counts

        # Both sets must contain every existing stratum
        if np.any(val_counts == 0) or np.any(train_counts == 0):
            continue

        valid_candidates += 1

        val_ratios = val_counts / totals
        total_val_ratio = val_counts.sum() / totals.sum()

        score = (
            np.max(np.abs(val_ratios - VAL_RATIO))
            + abs(total_val_ratio - VAL_RATIO)
        )

        if score < best_score:
            best_score = score
            best_split = (train_idx, val_idx)

    if best_split is None:
        raise RuntimeError("No valid group split found.")

    train_idx, val_idx = best_split

    train_groups = set(group_counts.index[train_idx])
    val_groups = set(group_counts.index[val_idx])

    internal_train = train_df.loc[
        train_df["train_group"].isin(train_groups)
    ].copy()

    internal_val = train_df.loc[
        train_df["train_group"].isin(val_groups)
    ].copy()

    # 4. Check data leakage
    group_overlap = train_groups & val_groups

    hash_overlap = (
        set(internal_train["signal_hash"])
        & set(internal_val["signal_hash"])
    )

    assert len(group_overlap) == 0
    assert len(hash_overlap) == 0

    assert len(internal_train) + len(internal_val) == len(train_df)

    assert set(internal_train["binary_label"]) == {0, 1}
    assert set(internal_val["binary_label"]) == {0, 1}

    # 5. Print summary
    print("=== SPLIT CONFIGURATION ===")
    print("Random seed:", SEED)
    print("Candidate splits:", N_CANDIDATES)
    print("Valid candidates:", valid_candidates)

    print("\n=== INTERNAL SPLIT ===")

    for name, subset in [
        ("Internal train", internal_train),
        ("Internal validation", internal_val),
    ]:
        print(f"\n{name}")
        print("Files:", len(subset))
        print("Ratio (%):", round(
            100 * len(subset) / len(train_df), 4
        ))
        print("Groups:", subset["train_group"].nunique())
        print("Labels:")
        print(subset["binary_label"].value_counts().sort_index())

    # 6. Print equipment/label support without raw identifiers
    train_counts = counts[train_idx].sum(axis=0)
    val_counts = counts[val_idx].sum(axis=0)

    cohort_ids = {}
    rows = []

    for i, (equipment, sensor, label) in enumerate(
        group_counts.columns
    ):
        key = (equipment, sensor)

        if key not in cohort_ids:
            cohort_ids[key] = f"E{len(cohort_ids) + 1:02d}"

        rows.append({
            "cohort": cohort_ids[key],
            "label": label,
            "train_files": train_counts[i],
            "val_files": val_counts[i],
            "train_groups": np.count_nonzero(
                counts[train_idx, i]
            ),
            "val_groups": np.count_nonzero(
                counts[val_idx, i]
            ),
            "val_ratio_pct": round(
                100 * val_counts[i] / totals[i], 2
            ),
        })

    support = pd.DataFrame(rows)

    print("\n=== EQUIPMENT / LABEL SUPPORT ===")
    print(support.to_string(index=False))

    print("\n=== LEAKAGE CHECK ===")
    print("Group overlap:", len(group_overlap))
    print("Signal hash overlap:", len(hash_overlap))

    # 7. Save fixed group assignments
    reference = pd.DataFrame({
        "train_group": sorted(train_groups | val_groups)
    })

    reference["internal_split"] = np.where(
        reference["train_group"].isin(train_groups),
        "train",
        "validation",
    )

    assert len(reference) == 10904

    reference.to_csv(
        OUTPUT_PATH,
        index=False,
        mode="x",
    )

    print("\nSaved:", OUTPUT_PATH)
    print("INTERNAL GROUP SPLIT PASSED")


if __name__ == "__main__":
    main()
