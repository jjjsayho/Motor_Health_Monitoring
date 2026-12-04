import pandas as pd
import numpy as np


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