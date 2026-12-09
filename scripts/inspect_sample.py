import pandas as pd
from pathlib import Path
from src.time_features import (
    calculate_rms,
    calculate_mean_rms,
    calculate_rms_deviation,
    extract_time_features
)
from src.data_loader import load_waveform
from src.frequency_features import (
    calculate_fft,
    calculate_psd,
    extract_frequency_features
)

# 1. 프로젝트 및 데이터 경로 설정
project_dir = Path(__file__).resolve().parents[1]
data_root = project_dir.parent / "2020-02-125.기계시설물고장예지_sample"

inventory_path = (
    project_dir.parent
    / "Motor_Data_Validation"
    / "Motor_Data_Followup"
    / "motor_followup_results"
    / "motor_primary_current_2p2kw_local.csv"
)

# 2. 분석 목록 불러오기
df = pd.read_csv(inventory_path)

# 3. 동일 장비, 센서, 사양 선택
selected = df[
    (df["equipment"] == "A002") &
    (df["sensor"] == "S002") &
    (df["spec_variant"] == "V003")
]

# 4. 정상 및 고장 파일 각각 하나씩 선택
normal = selected[selected["binary_label"] == 0].iloc[0]
fault = selected[selected["binary_label"] == 1].iloc[0]

# 5. 원본 파일 경로 생성
normal_path = data_root / normal["relative_path"]
fault_path = data_root / fault["relative_path"]

# 6. 실제 파일 존재 여부 확인
print("Normal label:", normal["label"])
print("Normal file exists:", normal_path.is_file())

print("Fault label:", fault["label"])
print("Fault file exists:", fault_path.is_file())

# 7. 메타데이터 읽기
with open(normal_path, "r", encoding="utf-8-sig") as f:
    print("\n===== Normal Metadata =====")

    for i in range(9):
        line = f.readline().strip()
        print(f"{i+1}: {line}")

# 8. 원시 전류 데이터 읽기
waveform = load_waveform(normal_path)

print("\n===== Waveform Data =====")
print("Shape:", waveform.shape)
print(waveform.head())

print("\n===== Data Types =====")
print(waveform.dtypes)

print("\n===== Missing Values =====")
print(waveform.isna().sum())

# 9. 샘플링 정보 계산
import numpy as np

time = waveform["Time"].to_numpy()

# 연속된 샘플 사이의 시간 간격
dt = np.diff(time)

# 평균 샘플링 주기
Ts = np.mean(dt)

# 샘플링 주파수
fs = 1 / Ts

# 전체 샘플 개수
N = len(time)

print("\n===== Sampling Information =====")
print("Number of samples:", N)
print("Sampling period:", Ts, "s")
print("Sampling frequency:", fs, "Hz")
print("Signal duration:", N * Ts, "s")

# 샘플링 간격의 균일성 확인
print("Uniform sampling:", np.allclose(dt, Ts))

# 10. 3-phase current waveform visualization
import matplotlib.pyplot as plt

R = waveform["R"].to_numpy()
S = waveform["S"].to_numpy()
T = waveform["T"].to_numpy()

plt.figure(figsize=(12, 5))

plt.plot(time, R, label="R phase", color="red")
plt.plot(time, S, label="S phase", color="green")
plt.plot(time, T, label="T phase", color="blue")

plt.xlabel("Time (s)")
plt.ylabel("Current (recorded scale)")
plt.title("Normal Motor - 3 Phase Current")

plt.legend()
plt.grid(True)
plt.xlim(time[0], time[0] + 0.1)
plt.tight_layout()

# plt.show()

# 11. Fault waveform parsing
fault_waveform = load_waveform(fault_path)

# 12. Normal vs Fault comparison
fig, axes = plt.subplots(
    2, 1, figsize=(12, 8),
    sharex=True,
    sharey=True
)

for phase, color in zip(["R", "S", "T"],
                        ["red", "green", "blue"]):

    axes[0].plot(
        waveform["Time"],
        waveform[phase],
        label=phase,
        color=color
    )

    axes[1].plot(
        fault_waveform["Time"],
        fault_waveform[phase],
        label=phase,
        color=color
    )

axes[0].set_title("Normal Motor")
axes[1].set_title("Rotor Imbalance")

for ax in axes:
    ax.set_ylabel("Current (recorded scale)")
    ax.legend()
    ax.grid(True)

axes[1].set_xlabel("Time (s)")
axes[1].set_xlim(time[0], time[0] + 0.1)

plt.tight_layout()

# 13. RMS calculation
print("\n===== RMS Comparison =====")

for phase in ["R", "S", "T"]:
    normal_rms = calculate_rms(
        waveform[phase].to_numpy()
    )

    fault_rms = calculate_rms(
        fault_waveform[phase].to_numpy()
    )

    print(f"{phase} phase")
    print(f"  Normal RMS: {normal_rms:.6f}")
    print(f"  Fault RMS:  {fault_rms:.6f}")

# 14. RMS validation
import csv

print("\n===== RMS Validation =====")

for path, data, label in [
    (normal_path, waveform, "Normal"),
    (fault_path, fault_waveform, "Fault")
]:
    # Read RMS metadata (8th row)
    with open(path, "r", encoding="utf-8-sig") as f:
        reader = csv.reader(f)

        for _ in range(8):
            row = next(reader)

    # Extract RMS values from metadata
    header_rms = [
        float(value) for value in row[1:]
        if value.strip()
    ]

    # Calculate RMS from raw waveform
    calculated_rms = [
        calculate_rms(data[phase].to_numpy())
        for phase in ["R", "S", "T"]
    ]

    # Compare calculated and reference values
    result = np.isclose(
        calculated_rms,
        header_rms,
        rtol=0.001,
        atol=0.000001
    )

    print(f"\n{label}")

    for phase, match in zip(["R", "S", "T"], result):
        print(f"{phase} phase match: {match}")

# 15. Mean RMS calculation
normal_rms_values = np.array([
    calculate_rms(waveform[phase].to_numpy())
    for phase in ["R", "S", "T"]
])

fault_rms_values = np.array([
    calculate_rms(fault_waveform[phase].to_numpy())
    for phase in ["R", "S", "T"]
])

normal_mean = calculate_mean_rms(normal_rms_values)
fault_mean = calculate_mean_rms(fault_rms_values)

print("\n===== Mean RMS =====")
print(f"Normal: {normal_mean:.6f}")
print(f"Fault:  {fault_mean:.6f}")

# 16. RMS deviation calculation
normal_deviation = calculate_rms_deviation(normal_rms_values)
fault_deviation = calculate_rms_deviation(fault_rms_values)

print("\n===== RMS Deviation =====")
print(f"Normal: {normal_deviation:.6f}%")
print(f"Fault:  {fault_deviation:.6f}%")

# 17. Integrated time feature extraction
normal_features = extract_time_features(waveform)
fault_features = extract_time_features(fault_waveform)

comparison = pd.DataFrame(
    [normal_features, fault_features],
    index=["Normal", "Fault"]
).T

print("\n===== Time Feature Comparison =====")
print(comparison)
print("Number of features:", len(normal_features))

# 18. FFT comparison

fig, axes = plt.subplots(
    3, 1,
    figsize=(12, 10),
    sharex=True
)

print("\n===== FFT Comparison =====")

for i, phase in enumerate(["R", "S", "T"]):

    normal_freq, normal_amp = calculate_fft(
        waveform[phase].to_numpy(), fs
    )

    fault_freq, fault_amp = calculate_fft(
        fault_waveform[phase].to_numpy(), fs
    )

    axes[i].plot(
        normal_freq, normal_amp,
        label="Normal", color="blue"
    )

    axes[i].plot(
        fault_freq, fault_amp,
        label="Fault", color="orange"
    )

    axes[i].set_title(f"{phase} Phase FFT")
    axes[i].set_ylabel("Amplitude (recorded scale)")
    axes[i].set_xlim(0, 300)
    axes[i].legend()
    axes[i].grid(True)

    # Dominant frequency excluding DC
    normal_idx = np.argmax(normal_amp[1:]) + 1
    fault_idx = np.argmax(fault_amp[1:]) + 1

    print(f"\n{phase} phase")
    print("Normal dominant frequency:",
          normal_freq[normal_idx], "Hz")
    print("Fault dominant frequency:",
          fault_freq[fault_idx], "Hz")

axes[-1].set_xlabel("Frequency (Hz)")

plt.tight_layout()

# 19. PSD comparison

fig, axes = plt.subplots(
    3, 1,
    figsize=(12, 10),
    sharex=True,
    sharey=True
)

for i, phase in enumerate(["R", "S", "T"]):

    normal_freq, normal_psd = calculate_psd(
        waveform[phase].to_numpy(), fs
    )

    fault_freq, fault_psd = calculate_psd(
        fault_waveform[phase].to_numpy(), fs
    )

    axes[i].semilogy(
        normal_freq,
        np.maximum(normal_psd, 1e-16),
        label="Normal",
        color="blue"
    )

    axes[i].semilogy(
        fault_freq,
        np.maximum(fault_psd, 1e-16),
        label="Fault",
        color="orange"
    )

    axes[i].set_title(f"{phase} Phase PSD")
    axes[i].set_ylabel("PSD (recorded scale²/Hz)")
    axes[i].set_xlim(0, 1000)
    axes[i].legend()
    axes[i].grid(True)

axes[-1].set_xlabel("Frequency (Hz)")

plt.tight_layout()

# 20. Frequency feature extraction

normal_freq_features = extract_frequency_features(waveform)
fault_freq_features = extract_frequency_features(fault_waveform)

comparison = pd.DataFrame(
    [normal_freq_features, fault_freq_features],
    index=["Normal", "Fault"]
).T

print("\n===== Frequency Feature Comparison =====")
print(comparison)
print("Number of features:", len(normal_freq_features))

plt.show()