import numpy as np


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

# Test
if __name__ == "__main__":
    test_signal = np.array([2, 4, -2, -4])

    print(calculate_rms(test_signal))
    print("Peak:", calculate_peak(test_signal))
    print("STD:", calculate_std(test_signal))