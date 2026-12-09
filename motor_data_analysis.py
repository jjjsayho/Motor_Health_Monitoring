# -*- coding: utf-8 -*-
"""산업용 전동기 상태 진단 — 데이터분석과 정보시각화 제출용 통합 코드.

데이터 출처: AI-Hub 238 기계시설물 고장 예지 센서
https://aihub.or.kr/aihubdata/data/view.do?dataSetSn=238

실행: 프로젝트 Motor_Health_Monitoring의 루트에 이 파일을 저장하고
    python motor_data_analysis.py
필요 패키지: numpy, pandas, matplotlib (기존 프로젝트 가상환경 사용 권장).
다른 데이터 경로는 --data-root, --inventory, --output-dir로 지정할 수 있다.
--show를 추가하면 저장 후 그래프 창을 표시한다.

입력: 기존 검증으로 확정한 2.2 kW 전류 1,446개 원본 CSV 및
motor_primary_current_2p2kw_local.csv (파일 경로, 라벨, 추정 회차 등).
데이터 선정/중복 제거 및 회차 추정은 기존 검증 단계의 결과를 재사용한다.
원본 CSV와 분석 목록은 포함하지 않으며 수정하지 않는다.
파일 하나로 코드를 실행할 수 있지만 위 입력 데이터가 별도로 필요하다.

기존 모듈의 계산식과 그래프 설정을 유지하여 단일 파일로 통합했다.
평가 폴드, 날짜 참조, 대표 파일 및 합성 신호 실습 코드는 이번 분석
그래프 재현에 직접 필요하지 않아 제외했다. AI 학습은 포함하지 않는다.
출력은 기본적으로 results/submission_run 아래에 별도로 저장한다.
파일별/회차별 상세 결과는 로컬 전용으로 관리한다.
전류 단위는 기록 스케일, PSD는 기록 스케일²/Hz이며 실제 소비전력이 아니다.
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt



# ======================================================================
# 1. 데이터 로더 (src/data_loader.py)
# ======================================================================

def load_waveform(path):

    # 1. Parse raw waveform
    waveform = pd.read_csv(
        path,
        encoding="utf-8-sig",
        skiprows=9,
        header=None,
        usecols=[0, 1, 2, 3],
        names=["Time", "R", "S", "T"]
    )

    # 2. Validate data shape
    if waveform.shape != (2000, 4):
        raise ValueError("Invalid waveform shape")

    # 3. Convert to numeric data
    waveform = waveform.apply(pd.to_numeric, errors="raise")

    # 4. Validate missing and infinite values
    if not np.isfinite(waveform.to_numpy()).all():
        raise ValueError("Invalid numeric values")

    # 5. Validate sampling interval
    time = waveform["Time"].to_numpy()
    dt = np.diff(time)

    if not np.allclose(dt, 0.0005):
        raise ValueError("Invalid sampling interval")

    return waveform


# ======================================================================
# 2. 시간 영역 특징 (src/time_features.py)
# ======================================================================

def calculate_rms(signal):
    # 1. Square
    squared = signal ** 2

    # 2. Mean
    mean_squared = np.mean(squared)

    # 3. Root
    rms = np.sqrt(mean_squared)

    return rms

def calculate_mean_rms(rms_values):
    mean_rms = np.mean(rms_values)

    return mean_rms

def calculate_rms_deviation(rms_values):
    # 1. Calculate mean RMS
    mean_rms = calculate_mean_rms(rms_values)

    # Prevent division by near-zero values
    if mean_rms <= 1e-12:
        return np.nan

    # 2. Calculate absolute deviations
    deviations = np.abs(rms_values - mean_rms)

    # 3. Find maximum deviation
    max_deviation = np.max(deviations)

    # 4. Calculate deviation percentage
    deviation_rate = (max_deviation / mean_rms) * 100

    return deviation_rate

def calculate_peak(signal):
    peak = np.max(np.abs(signal))

    return peak

def calculate_std(signal):
    std = np.std(signal)

    return std

def extract_time_features(waveform):
    features = {}
    rms_values = []

    for phase in ["R", "S", "T"]:
        signal = waveform[phase].to_numpy()

        rms = calculate_rms(signal)

        features[f"rms_{phase}"] = rms
        features[f"peak_{phase}"] = calculate_peak(signal)
        features[f"std_{phase}"] = calculate_std(signal)

        rms_values.append(rms)

    rms_values = np.array(rms_values)

    features["mean_rms"] = calculate_mean_rms(rms_values)
    features["rms_deviation"] = calculate_rms_deviation(rms_values)

    return features


# ======================================================================
# 3. 주파수 영역 특징 (src/frequency_features.py)
# ======================================================================

def calculate_fft(signal, fs=2000):

    # 1. Remove DC component
    signal = signal - np.mean(signal)

    # 2. Number of samples
    N = len(signal)

    # 3. Apply Hann window
    window = np.hanning(N)
    windowed_signal = signal * window

    # 4. Calculate FFT
    fft_result = np.fft.rfft(windowed_signal)

    # 5. Generate frequency axis
    freq = np.fft.rfftfreq(N, d=1/fs)

    # 6. Amplitude correction
    amplitude = np.abs(fft_result) / np.sum(window)

    if N % 2 == 0:
        amplitude[1:-1] *= 2
    else:
        amplitude[1:] *= 2

    return freq, amplitude

def calculate_psd(signal, fs=2000):

    # 1. Remove DC component
    signal = signal - np.mean(signal)

    N = len(signal)

    # 2. Apply Hann window
    window = np.hanning(N)
    windowed_signal = signal * window

    # 3. Calculate FFT
    fft_result = np.fft.rfft(windowed_signal)

    # 4. Generate frequency axis
    freq = np.fft.rfftfreq(N, d=1/fs)

    # 5. PSD normalization
    psd = (
        np.abs(fft_result) ** 2
        / (fs * np.sum(window ** 2))
    )

    # 6. One-sided PSD correction
    if N % 2 == 0:
        psd[1:-1] *= 2
    else:
        psd[1:] *= 2

    return freq, psd

def extract_frequency_features(waveform, fs=2000):

    # 1. Calculate PSD for each phase
    phase_psds = []

    for phase in ["R", "S", "T"]:
        signal = waveform[phase].to_numpy()

        freq, psd = calculate_psd(signal, fs)
        phase_psds.append(psd)

    # 2. Average PSD across three phases
    mean_psd = np.mean(phase_psds, axis=0)

    df = freq[1] - freq[0]

    # 3. Total power
    total_power = np.sum(mean_psd) * df

    if not np.isfinite(total_power) or total_power <= 1e-12:
        raise ValueError("Invalid total PSD power")

    # 4. Dominant frequency excluding DC
    dominant_idx = np.argmax(mean_psd[1:]) + 1

    # 5. Frequency band masks
    band_60 = (freq >= 55) & (freq <= 65)

    low_band = (freq >= 1) & (freq < 50)

    high_band = (freq >= 300) & (freq <= 1000)

    harmonic_band = np.zeros(len(freq), dtype=bool)

    for harmonic in [180, 300, 420, 540]:
        harmonic_band |= (
            np.abs(freq - harmonic) <= 2
        )

    # 6. Extract features
    features = {
        "dominant_freq": freq[dominant_idx],

        "psd_total_power": total_power,

        "band_60_power_ratio":
            np.sum(mean_psd[band_60]) * df
            / total_power * 100,

        "low_freq_power_ratio":
            np.sum(mean_psd[low_band]) * df
            / total_power * 100,

        "odd_harmonic_power_ratio":
            np.sum(mean_psd[harmonic_band]) * df
            / total_power * 100,

        "high_freq_power_ratio":
            np.sum(mean_psd[high_band]) * df
            / total_power * 100
    }

    return features


# ======================================================================
# 4. 시간 영역 일괄 추출 (scripts/extract_features.py)
# ======================================================================

def run_time_extraction(project_dir, data_root, inventory_path):
    # 1. Set paths



    output_path = project_dir / "local_data" / "time_features.csv"


    # 2. Load inventory
    df = pd.read_csv(inventory_path)

    if len(df) != 1446 or not df["file_id"].is_unique:
        raise ValueError("Invalid inventory")

    results = []
    total = len(df)


    # 3. Process all CSV files
    for index, row in enumerate(df.itertuples(index=False), start=1):

        path = data_root / row.relative_path

        # Load waveform
        waveform = load_waveform(path)

        # Extract 11 time-domain features
        features = extract_time_features(waveform)

        # Add file information
        record = {
            "file_id": row.file_id,
            "equipment": row.equipment,
            "sensor": row.sensor,
            "label": row.label,
            "binary_label": row.binary_label,
            "estimated_session": row.estimated_session,
            "spec_variant": row.spec_variant
        }

        record.update(features)
        results.append(record)

        # Show progress
        if index % 100 == 0 or index == total:
            print(f"Processed: {index}/{total}")


    # 4. Create feature DataFrame
    feature_df = pd.DataFrame(results)


    # 5. Save results locally
    feature_df.to_csv(output_path, index=False)


    # 6. Print summary
    print("\n===== Feature Extraction Summary =====")
    print("Shape:", feature_df.shape)

    print("\nLabel Counts:")
    print(feature_df["label"].value_counts())

    print("\nMissing Values:")
    print(feature_df.isna().sum())

    print("\nSaved:", output_path.name)


# ======================================================================
# 5. 주파수 영역 일괄 추출 (scripts/extract_frequency_features.py)
# ======================================================================

def run_frequency_extraction(project_dir, data_root, inventory_path):
    # 1. Set paths



    output_path = project_dir / "local_data" / "frequency_features.csv"


    # 2. Load inventory
    df = pd.read_csv(inventory_path)

    if len(df) != 1446 or not df["file_id"].is_unique:
        raise ValueError("Invalid inventory")

    results = []
    total = len(df)


    # 3. Process all CSV files
    for index, row in enumerate(df.itertuples(index=False), start=1):

        path = data_root / row.relative_path

        # Load waveform
        waveform = load_waveform(path)

        # Extract 6 frequency-domain features
        features = extract_frequency_features(waveform)

        # Add file information
        record = {
            "file_id": row.file_id,
            "equipment": row.equipment,
            "sensor": row.sensor,
            "label": row.label,
            "binary_label": row.binary_label,
            "estimated_session": row.estimated_session,
            "spec_variant": row.spec_variant
        }

        record.update(features)
        results.append(record)

        # Show progress
        if index % 100 == 0 or index == total:
            print(f"Processed: {index}/{total}")


    # 4. Create feature DataFrame
    feature_df = pd.DataFrame(results)

    # Validate extracted frequency features
    if feature_df.shape != (1446, 13):
        raise ValueError("Invalid feature table shape")

    if not feature_df["file_id"].is_unique:
        raise ValueError("Duplicate file IDs")

    feature_columns = [
        "dominant_freq",
        "psd_total_power",
        "band_60_power_ratio",
        "low_freq_power_ratio",
        "odd_harmonic_power_ratio",
        "high_freq_power_ratio"
    ]

    if not np.isfinite(
        feature_df[feature_columns].to_numpy()
    ).all():
        raise ValueError("Invalid frequency features")

    if not (feature_df["psd_total_power"] > 0).all():
        raise ValueError("Invalid PSD power")

    ratio_columns = [
        col for col in feature_columns
        if col.endswith("_ratio")
    ]

    ratios = feature_df[ratio_columns]

    if not (
        (ratios >= -1e-10) &
        (ratios <= 100 + 1e-10)
    ).all().all():
        raise ValueError("Invalid power ratios")

    print("Frequency feature validation: True")


    # 5. Save results locally
    feature_df.to_csv(output_path, index=False)


    # 6. Print summary
    print("\n===== Feature Extraction Summary =====")
    print("Shape:", feature_df.shape)

    print("\nLabel Counts:")
    print(feature_df["label"].value_counts())

    print("\nMissing Values:")
    print(feature_df.isna().sum())

    print("\nSaved:", output_path.name)


# ======================================================================
# 6. 특징 테이블 결합 (scripts/merge_features.py)
# ======================================================================

def run_merge(project_dir):
    # 1. Set paths
    data_dir = project_dir / "local_data"

    time_df = pd.read_csv(data_dir / "time_features.csv")
    freq_df = pd.read_csv(data_dir / "frequency_features.csv")

    # 2. Validate file IDs
    for df in [time_df, freq_df]:
        if len(df) != 1446:
            raise ValueError("Invalid number of files")

        if df["file_id"].isna().any():
            raise ValueError("Missing file ID")

        if not df["file_id"].is_unique:
            raise ValueError("Duplicate file IDs")

    # 3. Check missing or different file IDs
    if set(time_df["file_id"]) != set(freq_df["file_id"]):
        raise ValueError("File ID mismatch")

    print("File ID validation: True")

    # 4. Align rows by file ID
    time_df = time_df.set_index("file_id").sort_index()
    freq_df = freq_df.set_index("file_id").sort_index()

    # 5. Validate metadata consistency
    metadata_columns = [
        "equipment",
        "sensor",
        "label",
        "binary_label",
        "estimated_session",
        "spec_variant"
    ]

    for col in metadata_columns:
        if time_df[col].isna().any() or freq_df[col].isna().any():
            raise ValueError(f"Missing metadata: {col}")

        if not time_df[col].equals(freq_df[col]):
            raise ValueError(f"Metadata mismatch: {col}")

    print("Metadata validation: True")

    # 6. Remove duplicate metadata from frequency table
    freq_only = freq_df.drop(columns=metadata_columns)

    # 7. One-to-one merge
    combined = pd.merge(
        time_df,
        freq_only,
        left_index=True,
        right_index=True,
        how="inner",
        validate="one_to_one"
    ).reset_index()

    # 8. Validate final table
    if combined.shape != (1446, 24):
        raise ValueError("Invalid combined table shape")

    if combined.isna().any().any():
        raise ValueError("Missing values in combined table")

    feature_columns = [
        col for col in combined.columns
        if col not in ["file_id"] + metadata_columns
    ]

    if len(feature_columns) != 17:
        raise ValueError("Invalid feature count")

    if not np.isfinite(
        combined[feature_columns].to_numpy()
    ).all():
        raise ValueError("Invalid feature values")

    # 9. Save combined features locally
    output_path = data_dir / "combined_features.csv"
    combined.to_csv(output_path, index=False)

    # 10. Print summary
    print("\n===== Combined Feature Summary =====")
    print("Shape:", combined.shape)
    print("Number of features:", len(feature_columns))
    print("Unique file IDs:", combined["file_id"].is_unique)
    print("Missing values:", combined.isna().sum().sum())

    print("\nLabel Counts:")
    print(combined["label"].value_counts())

    print("\nSaved:", output_path.name)


# ======================================================================
# 7. 파일 및 추정 회차 단위 기초 통계 (scripts/analyze_statistics.py)
# ======================================================================

def run_statistics(project_dir):
    # 1. Load feature dataset

    df = pd.read_csv(
        project_dir / "local_data" / "combined_features.csv"
    )

    # 2. Select features for exploratory analysis
    features = [
        "mean_rms",
        "rms_deviation",
        "band_60_power_ratio",
        "low_freq_power_ratio",
        "odd_harmonic_power_ratio",
        "high_freq_power_ratio"
    ]

    # 3. File-level statistics
    file_stats = (
        df.groupby(["equipment", "label"])[features]
        .agg(["count", "mean", "std", "median", "min", "max"])
    )

    # 4. Calculate session-level representative values
    session_df = (
        df.groupby(
            ["equipment", "label", "estimated_session"]
        )[features]
        .median()
        .reset_index()
    )

    # 5. Session-level statistics
    session_stats = (
        session_df.groupby(["equipment", "label"])[features]
        .agg(["count", "mean", "std", "median", "min", "max"])
    )

    # 6. Save results
    output_dir = project_dir / "results" / "tables"
    output_dir.mkdir(parents=True, exist_ok=True)

    file_stats.to_csv(
        output_dir / "file_statistics.csv"
    )

    session_stats.to_csv(
        output_dir / "session_statistics.csv"
    )

    session_df.to_csv(
        project_dir / "local_data" / "session_features.csv",
        index=False
    )

    # 7. Print summary
    print("===== File Counts =====")
    print(df.groupby(["equipment", "label"]).size())

    print("\n===== Session Counts =====")
    print(session_df.groupby(["equipment", "label"]).size())

    print("\nUnique sessions:",
          df["estimated_session"].nunique())

    print("Label-specific session rows:", len(session_df))

    print("\n===== File-level Median =====")
    print(
        df.groupby(["equipment", "label"])[features]
        .median()
        .round(4)
        .to_string()
    )

    print("\n===== Session-level Median =====")
    print(
        session_df.groupby(["equipment", "label"])[features]
        .median()
        .round(4)
        .to_string()
    )


# ======================================================================
# 8. 상관관계와 특이값 분석 (scripts/analyze_correlation.py)
# ======================================================================

def run_correlation(project_dir):
    # 1. Load dataset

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


# ======================================================================
# 9. 핵심 그래프 1: RMS와 상간 편차율 (scripts/plot_time_features.py)
# ======================================================================

def plot_time_features(project_dir):
    # 1. Load session-level features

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


# ======================================================================
# 10. 핵심 그래프 2: A002 PSD 중앙값 및 IQR (scripts/plot_psd_comparison.py)
# ======================================================================

def plot_psd_comparison(project_dir, data_root, inventory_path):
    # 1. Set paths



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


# ======================================================================
# 11. 통합 실행
# ======================================================================

def main():
    script_dir = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(
        description="전동기 전류 특징 추출, 통계 분석 및 그래프 재현"
    )
    parser.add_argument(
        "--data-root", type=Path,
        default=script_dir.parent / "2020-02-125.기계시설물고장예지_sample",
        help="원본 CSV 폴더"
    )
    parser.add_argument(
        "--inventory", type=Path,
        default=(script_dir.parent / "Motor_Data_Validation"
                 / "Motor_Data_Followup" / "motor_followup_results"
                 / "motor_primary_current_2p2kw_local.csv"),
        help="기존 검증으로 선정한 1,446개 파일 목록 CSV"
    )
    parser.add_argument(
        "--output-dir", type=Path,
        default=script_dir / "results" / "submission_run",
        help="별도 실행 결과 폴더 (기존 프로젝트 결과 보존)"
    )
    parser.add_argument("--show", action="store_true", help="그래프 창 표시")
    args = parser.parse_args()

    data_root = args.data_root.resolve()
    inventory_path = args.inventory.resolve()
    project_dir = args.output_dir.resolve()

    if not data_root.is_dir():
        parser.error(f"원본 데이터 폴더가 없습니다: {data_root}")
    if not inventory_path.is_file():
        parser.error(f"기존 분석 목록이 없습니다: {inventory_path}")

    for folder in ["local_data", "results/tables", "results/figures"]:
        (project_dir / folder).mkdir(parents=True, exist_ok=True)

    print("\n===== 1. Time-domain extraction =====")
    run_time_extraction(project_dir, data_root, inventory_path)
    print("\n===== 2. Frequency-domain extraction =====")
    run_frequency_extraction(project_dir, data_root, inventory_path)
    print("\n===== 3. Feature merge =====")
    run_merge(project_dir)
    print("\n===== 4. Descriptive statistics =====")
    run_statistics(project_dir)
    print("\n===== 5. Correlation and quality checks =====")
    run_correlation(project_dir)
    print("\n===== 6. Main figures =====")
    plot_time_features(project_dir)
    plot_psd_comparison(project_dir, data_root, inventory_path)

    print("\n===== Analysis complete =====")
    print("Figures:", project_dir / "results" / "figures")
    if args.show:
        plt.show()
    else:
        plt.close("all")


if __name__ == "__main__":
    main()
