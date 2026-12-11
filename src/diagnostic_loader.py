import csv
from pathlib import Path

import numpy as np
import pandas as pd


# 1. Define input specifications
SAMPLE_RATE = 2000
SAMPLE_COUNT = 2000
SAMPLE_INTERVAL = 1 / SAMPLE_RATE

WAVEFORM_COLUMNS = ["Time", "R", "S", "T"]


# 2. Load and validate diagnostic CSV
def load_diagnostic_waveform(path):

    path = Path(path)

    # Check file existence
    if not path.is_file():
        raise FileNotFoundError("CSV file not found")

    if path.suffix.lower() != ".csv":
        raise ValueError("Input file must be a CSV file")

    # Read CSV only once
    with path.open(
        "r",
        encoding="utf-8-sig",
        newline=""
    ) as f:
        rows = list(csv.reader(f, strict=True))

    # Remove trailing blank lines
    while rows and (
        not rows[-1]
        or all(not cell.strip() for cell in rows[-1])
    ):
        rows.pop()

    if not rows or not rows[0]:
        raise ValueError("CSV file is empty or invalid")

    # 3. Detect CSV format
    first_key = rows[0][0].split(":")[0].strip().lower()

    if first_key == "date":

        # AI-Hub format: 9 metadata rows
        signal_rows = rows[9:]

    elif [cell.strip().lower() for cell in rows[0]] == [
        "time", "r", "s", "t"
    ]:

        # Standard CSV with column names
        signal_rows = rows[1:]

    else:

        # Standard CSV without column names
        signal_rows = rows

    # 4. Validate sample count
    if len(signal_rows) != SAMPLE_COUNT:
        raise ValueError(
            f"Expected {SAMPLE_COUNT} samples, "
            f"received {len(signal_rows)}"
        )

    # 5. Validate columns and convert numeric values
    values = []

    for index, row in enumerate(signal_rows, start=1):

        # Allow trailing empty CSV fields
        while len(row) > 4 and not row[-1].strip():
            row.pop()

        if len(row) != 4:
            raise ValueError(
                f"Invalid column count at sample {index}"
            )

        try:
            values.append([float(cell) for cell in row])

        except ValueError:
            raise ValueError(
                f"Invalid numeric value at sample {index}"
            ) from None

    data = np.asarray(values, dtype=np.float64)

    # 6. Validate NaN and infinity
    if not np.isfinite(data).all():
        raise ValueError("NaN or infinite values detected")

    # 7. Validate sampling interval
    time = data[:, 0]
    dt = np.diff(time)

    if not np.allclose(dt, SAMPLE_INTERVAL):
        raise ValueError(
            "Invalid sampling interval: expected 0.0005 s"
        )

    # 8. Reject constant current channels
    for index, phase in enumerate(["R", "S", "T"], start=1):

        signal = data[:, index]

        if np.all(signal == signal[0]):
            raise ValueError(
                f"Constant current channel detected: {phase}"
            )

    # 9. Return validated waveform
    waveform = pd.DataFrame(
        data,
        columns=WAVEFORM_COLUMNS
    )

    return waveform