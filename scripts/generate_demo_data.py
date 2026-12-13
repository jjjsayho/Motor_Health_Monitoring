
from pathlib import Path

import numpy as np
import pandas as pd


FS = 2000
N = 2000
FREQ = 60

ROOT = Path(__file__).resolve().parents[1]
OUTPUT_DIR = ROOT / "data" / "demo"

rng = np.random.default_rng(42)

t = np.arange(N) / FS
theta = 2 * np.pi * FREQ * t

phases = np.array([
    0,
    -2 * np.pi / 3,
    2 * np.pi / 3
])


def generate_waveform(amplitudes, harmonic_ratio, noise_std):
    signals = []

    for amplitude, phase in zip(amplitudes, phases):
        fundamental = amplitude * np.sin(theta + phase)

        harmonic = (
            amplitude
            * harmonic_ratio
            * np.sin(3 * (theta + phase))
        )

        noise = rng.normal(0, noise_std, N)

        signals.append(fundamental + harmonic + noise)

    return pd.DataFrame({
        "Time": t,
        "R": signals[0],
        "S": signals[1],
        "T": signals[2]
    })


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    cases = [
        ("synthetic_01.csv", [3.6, 3.6, 3.6], 0.01, 0.015),
        ("synthetic_02.csv", [4.0, 3.95, 4.05], 0.015, 0.020),
        ("synthetic_03.csv", [3.0, 2.7, 3.2], 0.05, 0.030),
        ("synthetic_04.csv", [3.5, 2.8, 3.8], 0.08, 0.040),
    ]

    for name, amplitudes, harmonic, noise in cases:
        df = generate_waveform(amplitudes, harmonic, noise)

        path = OUTPUT_DIR / name

        if path.exists():
            raise FileExistsError(f"File already exists: {path}")

        df.to_csv(path, index=False, float_format="%.10f")

        print(f"Created: {name} | Shape: {df.shape}")

    print("SYNTHETIC DATA GENERATION COMPLETED")


if __name__ == "__main__":
    main()
