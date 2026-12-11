import numpy as np

from src.data_loader import load_waveform
from src.time_features import extract_time_features
from src.frequency_features import extract_frequency_features


# 1. Fix feature names and order
FEATURE_COLUMNS = [
    "rms_R",
    "rms_S",
    "rms_T",

    "peak_R",
    "peak_S",
    "peak_T",

    "std_R",
    "std_S",
    "std_T",

    "mean_rms",
    "rms_deviation",

    "dominant_freq",
    "psd_total_power",
    "band_60_power_ratio",
    "low_freq_power_ratio",
    "odd_harmonic_power_ratio",
    "high_freq_power_ratio"
]


# 2. Extract features from a loaded waveform
def extract_features_from_waveform(waveform):

    # Extract time-domain features
    time_features = extract_time_features(waveform)

    # Extract frequency-domain features
    frequency_features = extract_frequency_features(
        waveform,
        fs=2000
    )

    # Merge features
    features = {
        **time_features,
        **frequency_features
    }

    # Validate feature names and count
    if set(features) != set(FEATURE_COLUMNS):
        raise ValueError("Invalid feature columns")

    # Validate numeric values
    values = np.array(
        [features[name] for name in FEATURE_COLUMNS],
        dtype=np.float64
    )

    if not np.isfinite(values).all():
        raise ValueError("Non-finite feature values")

    # Return features in fixed order
    return {
        name: float(features[name])
        for name in FEATURE_COLUMNS
    }


# 3. Preserve existing file-based interface
def extract_all_features(path):

    waveform = load_waveform(path)

    return extract_features_from_waveform(waveform)