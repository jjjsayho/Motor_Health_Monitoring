import numpy as np
import matplotlib.pyplot as plt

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

# 3. Calculate FFT
fft_result = np.fft.rfft(signal)

# 4. Generate frequency axis
freq = np.fft.rfftfreq(N, d=1/fs)

# 5. Amplitude normalization
amplitude = np.abs(fft_result) / N
amplitude[1:-1] *= 2

# 6. Print results
print("FFT shape:", fft_result.shape)
print("Frequency spacing:", freq[1] - freq[0])
print("Maximum frequency:", freq[-1])

for f in [60, 120, 180]:
    index = np.argmin(np.abs(freq - f))
    print(f"{freq[index]} Hz: {amplitude[index]:.6f}")

# 7. Visualization
fig, axes = plt.subplots(2, 1, figsize=(12, 8))

axes[0].plot(time, signal)
axes[0].set_title("Synthetic Signal")
axes[0].set_xlabel("Time (s)")
axes[0].set_ylabel("Amplitude")
axes[0].set_xlim(0, 0.1)
axes[0].grid(True)

axes[1].plot(freq, amplitude)
axes[1].set_title("FFT Amplitude Spectrum")
axes[1].set_xlabel("Frequency (Hz)")
axes[1].set_ylabel("Amplitude")
axes[1].set_xlim(0, 300)
axes[1].grid(True)

plt.tight_layout()
plt.show()