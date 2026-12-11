import numpy as np

from matplotlib.figure import Figure

from src.frequency_features import (
    calculate_fft,
    calculate_psd
)


# 1. Define plotting configuration
PHASES = ["R", "S", "T"]

PHASE_COLORS = {
    "R": "tab:blue",
    "S": "tab:orange",
    "T": "tab:green"
}

SAMPLE_RATE = 2000


# 2. Create diagnostic graphs
def create_diagnostic_figure(result):

    waveform = result["waveform"]
    lr = result["lr_result"]

    time = waveform["Time"].to_numpy()

    fig = Figure(
        figsize=(10, 8),
        constrained_layout=True
    )

    ax_wave, ax_fft, ax_psd = fig.subplots(3, 1)

    phase_psds = []

    # 3. Plot waveform and FFT
    for phase in PHASES:

        signal = waveform[phase].to_numpy()
        color = PHASE_COLORS[phase]

        # Current waveform
        ax_wave.plot(
            time,
            signal,
            color=color,
            label=f"{phase} phase",
            linewidth=1.0
        )

        # FFT amplitude spectrum
        freq, amplitude = calculate_fft(
            signal,
            fs=SAMPLE_RATE
        )

        ax_fft.plot(
            freq,
            amplitude,
            color=color,
            label=f"{phase} phase",
            linewidth=1.0
        )

        # PSD calculation
        psd_freq, psd = calculate_psd(
            signal,
            fs=SAMPLE_RATE
        )

        phase_psds.append(psd)

    # 4. Calculate mean PSD
    mean_psd = np.mean(phase_psds, axis=0)

    # Avoid zero values on logarithmic axis
    positive_psd = np.where(
        mean_psd > 0,
        mean_psd,
        np.nan
    )

    ax_psd.semilogy(
        psd_freq,
        positive_psd,
        color="tab:blue",
        linewidth=1.0,
        label="Mean PSD"
    )

    # 5. Configure waveform graph
    ax_wave.set_title("Three-phase Current Waveform")
    ax_wave.set_xlabel("Time (s)")
    ax_wave.set_ylabel("Recorded scale")

    ax_wave.set_xlim(
        time[0],
        time[0] + 5 / 60
    )

    ax_wave.legend(loc="upper right")
    ax_wave.grid(True, alpha=0.3)

    # 6. Configure FFT graph
    ax_fft.set_title("FFT Amplitude Spectrum")
    ax_fft.set_xlabel("Frequency (Hz)")
    ax_fft.set_ylabel("Amplitude (recorded scale)")
    ax_fft.set_xlim(0, SAMPLE_RATE / 2)
    ax_fft.legend(loc="upper right")
    ax_fft.grid(True, alpha=0.3)

    # 7. Configure PSD graph
    ax_psd.set_title("Mean Power Spectral Density")
    ax_psd.set_xlabel("Frequency (Hz)")
    ax_psd.set_ylabel("Recorded scale^2/Hz")
    ax_psd.set_xlim(0, SAMPLE_RATE / 2)

    # Highlight fundamental frequency band
    ax_psd.axvspan(
        55, 65,
        color="tab:green",
        alpha=0.15,
        label="60 Hz band"
    )

    # Highlight odd harmonic bands
    for index, harmonic in enumerate(
        [180, 300, 420, 540]
    ):

        ax_psd.axvspan(
            harmonic - 2,
            harmonic + 2,
            color="tab:orange",
            alpha=0.2,
            label="Odd harmonic bands"
            if index == 0 else None
        )

    ax_psd.legend(loc="upper right")
    ax_psd.grid(True, alpha=0.3)

    # 8. Add diagnosis summary
    fig.suptitle(
        f"{result['file_name']}\n"
        f"AI Diagnosis: {lr['status']} | "
        f"Score: {lr['score']:.4f} | "
        f"Threshold: {lr['threshold']:.2f}",
        fontsize=12
    )

    return fig