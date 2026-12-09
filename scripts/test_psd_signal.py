import numpy as np
import matplotlib.pyplot as plt

from scipy.signal import periodogram
from src.frequency_features import calculate_psd

# 1. Sampling conditions
fs = 2000
N = 2000
time = np.arange(N) / fs

# 2. Generate synthetic signal
signal = (
    4.0 * np.sin(2 * np.pi * 60 * time)
    + 1.5 * np.sin(2 * np.pi * 120 * time)
    + 0.5 * np.sin(2 * np.pi * 180 * time)
)

# 3. Calculate PSD
freq, psd = calculate_psd(signal, fs)

df = freq[1] - freq[0]

# 4. Calculate integrated PSD
psd_power = np.sum(psd) * df

# 5. Calculate time-domain power
centered_signal = signal - np.mean(signal)

original_power = np.mean(centered_signal ** 2)

window = np.hanning(N)

windowed_power = (
    np.sum((centered_signal * window) ** 2)
    / np.sum(window ** 2)
)

# 6. Compare with SciPy reference
ref_freq, ref_psd = periodogram(
    signal,
    fs=fs,
    window=window,
    detrend="constant",
    return_onesided=True,
    scaling="density"
)

# 7. Validation
print("===== PSD Validation =====")

print("Theoretical power: 9.25")
print("Original signal power:", original_power)
print("Windowed signal power:", windowed_power)
print("Integrated PSD:", psd_power)

print("\nPower conservation:",
      np.isclose(psd_power, windowed_power,
                 rtol=1e-10, atol=1e-12))

print("Theoretical power match:",
      np.isclose(psd_power, 9.25,
                 rtol=1e-5, atol=1e-8))

print("Frequency axis match:",
      np.allclose(freq, ref_freq))

print("SciPy PSD match:",
      np.allclose(psd, ref_psd,
                  rtol=1e-10, atol=1e-12))

# 8. Visualization
plt.figure(figsize=(12, 5))

plt.plot(freq, psd, label="Calculated PSD")
plt.plot(freq, ref_psd, "--", label="SciPy PSD")

plt.title("Synthetic Signal - PSD Validation")
plt.xlabel("Frequency (Hz)")
plt.ylabel("Power Spectral Density")
plt.xlim(0, 300)
plt.legend()
plt.grid(True)
plt.tight_layout()

plt.show()