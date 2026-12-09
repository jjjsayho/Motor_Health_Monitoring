import numpy as np
import matplotlib.pyplot as plt

# 1. Sampling conditions
fs = 2000
N = 2000
time = np.arange(N) / fs

# 2. Off-bin synthetic signal
signal = 4.0 * np.sin(2 * np.pi * 60.5 * time)

# 3. Remove DC component
signal = signal - np.mean(signal)

# 4. FFT without window
freq = np.fft.rfftfreq(N, d=1/fs)

amp_original = np.abs(np.fft.rfft(signal)) / N
amp_original[1:-1] *= 2

# 5. Apply Hann window
window = np.hanning(N)
windowed_signal = signal * window

# 6. FFT with amplitude correction
amp_hann = np.abs(
    np.fft.rfft(windowed_signal)
) / np.sum(window)

amp_hann[1:-1] *= 2

# 7. Visualization
fig, axes = plt.subplots(2, 1, figsize=(12, 8))

axes[0].plot(time, signal, label="Original")
axes[0].plot(time, windowed_signal, label="Hann")
axes[0].set_xlabel("Time (s)")
axes[0].set_ylabel("Amplitude")
axes[0].legend()
axes[0].grid(True)

axes[1].semilogy(
    freq, np.maximum(amp_original, 1e-12),
    label="Without window"
)
axes[1].semilogy(
    freq, np.maximum(amp_hann, 1e-12),
    label="Hann window"
)
axes[1].set_xlabel("Frequency (Hz)")
axes[1].set_ylabel("Amplitude (log scale)")
axes[1].set_xlim(0, 200)
axes[1].legend()
axes[1].grid(True)

plt.tight_layout()

# 8. Hann amplitude correction validation
test_signal = 4.0 * np.sin(2 * np.pi * 60 * time)
test_signal -= np.mean(test_signal)

test_windowed = test_signal * window

fft_test = np.fft.rfft(test_windowed)

# Without Hann gain correction
amp_uncorrected = np.abs(fft_test) / N
amp_uncorrected[1:-1] *= 2

# With Hann gain correction
amp_corrected = np.abs(fft_test) / np.sum(window)
amp_corrected[1:-1] *= 2

# Find 60 Hz bin
idx = np.argmin(np.abs(freq - 60))

print("\n===== Hann Amplitude Validation =====")
print("Window sum:", np.sum(window))
print("Coherent gain:", np.mean(window))

print("Original amplitude: 4.0")
print("Uncorrected amplitude:", amp_uncorrected[idx])
print("Corrected amplitude:", amp_corrected[idx])

print("Amplitude match:",
      np.isclose(amp_corrected[idx], 4.0,
                 rtol=1e-6, atol=1e-8))

# 9. Hann amplitude correction visualization
fig2, axes2 = plt.subplots(
    2, 1, figsize=(12, 8), sharex=True
)

# Before correction
axes2[0].plot(freq, amp_uncorrected, color="orange")
axes2[0].set_title("60 Hz - Before Hann Gain Correction")

# After correction
axes2[1].plot(freq, amp_corrected, color="blue")
axes2[1].set_title("60 Hz - After Hann Gain Correction")

for ax in axes2:
    ax.set_xlim(50, 70)
    ax.set_ylim(0, 4.5)
    ax.set_ylabel("Amplitude")
    ax.set_xticks(np.arange(50, 71, 2))
    ax.axhline(4.0, color="red", linestyle="--",
               label="Original amplitude")
    ax.legend()
    ax.grid(True)

axes2[1].set_xlabel("Frequency (Hz)")

plt.tight_layout()
plt.show()