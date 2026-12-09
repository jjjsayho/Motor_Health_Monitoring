import numpy as np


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