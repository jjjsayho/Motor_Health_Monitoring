import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from src.feature_extractor import FEATURE_COLUMNS


# 1. Define model directory
PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODEL_DIR = PROJECT_ROOT / "models"

LR_MODEL_PATH = MODEL_DIR / "final_logistic_regression.joblib"


# 2. Load saved Logistic Regression model
def load_lr_model():

    # Check model file
    if not LR_MODEL_PATH.is_file():
        raise FileNotFoundError(
            "Logistic Regression model file not found"
        )

    # Load trusted local model
    bundle = joblib.load(LR_MODEL_PATH)

    pipeline = bundle["pipeline"]
    metadata = bundle["metadata"]

    # Validate feature order
    if metadata["feature_columns"] != FEATURE_COLUMNS:
        raise ValueError("Invalid metadata feature order")

    if list(pipeline.feature_names_in_) != FEATURE_COLUMNS:
        raise ValueError("Invalid pipeline feature order")

    # Validate feature count
    if pipeline.n_features_in_ != len(FEATURE_COLUMNS):
        raise ValueError("Invalid model feature count")

    # Validate classes
    if not np.array_equal(pipeline.classes_, [0, 1]):
        raise ValueError("Invalid model classes")

    if metadata["classes"] != [0, 1]:
        raise ValueError("Invalid metadata classes")

    # Validate classification threshold
    threshold = float(metadata["threshold"])

    if not np.isfinite(threshold) or not 0 <= threshold <= 1:
        raise ValueError("Invalid classification threshold")

    return pipeline, metadata

    # 3. Perform Logistic Regression inference
def predict_lr(features, pipeline, metadata):

    # Validate feature names
    if set(features) != set(FEATURE_COLUMNS):
        raise ValueError("Invalid input feature columns")

    # Create input DataFrame in fixed feature order
    X = pd.DataFrame(
        [[features[name] for name in FEATURE_COLUMNS]],
        columns=FEATURE_COLUMNS,
        dtype=np.float64
    )

    # Validate numeric values
    if not np.isfinite(X.to_numpy()).all():
        raise ValueError("Non-finite input feature values")

    # Find fault class index
    fault_index = np.where(pipeline.classes_ == 1)[0][0]

    # Calculate fault class score
    score = float(
        pipeline.predict_proba(X)[0, fault_index]
    )

    # Validate model score
    if not np.isfinite(score) or not 0 <= score <= 1:
        raise ValueError("Invalid model score")

    # Load saved classification threshold
    threshold = float(metadata["threshold"])

    # Classify motor condition
    prediction = int(score >= threshold)

    # Return diagnosis result
    return {
        "model": metadata["model"],
        "score": score,
        "threshold": threshold,
        "prediction": prediction,
        "status": "Fault suspected" if prediction == 1 else "Normal"
    }

# 4. Load saved RMS baseline
def load_rms_model():

    rms_model_path = MODEL_DIR / "final_rms_baseline.json"

    if not rms_model_path.is_file():
        raise FileNotFoundError(
            "RMS baseline model file not found"
        )

    with open(rms_model_path, encoding="utf-8") as f:
        metadata = json.load(f)

    # Validate feature name
    if metadata["feature"] != "mean_rms":
        raise ValueError("Invalid RMS feature")

    # Validate threshold
    threshold = float(metadata["threshold"])

    if not np.isfinite(threshold) or threshold < 0:
        raise ValueError("Invalid RMS threshold")

    # Validate classification direction
    if metadata["direction"] not in ["low", "high"]:
        raise ValueError("Invalid RMS direction")

    return metadata


# 5. Perform RMS baseline inference
def predict_rms(features, metadata):

    feature_name = metadata["feature"]
    value = float(features[feature_name])

    # Validate RMS value
    if not np.isfinite(value) or value < 0:
        raise ValueError("Invalid RMS value")

    threshold = float(metadata["threshold"])
    direction = metadata["direction"]

    # Classify motor condition
    if direction == "low":
        prediction = int(value <= threshold)

    elif direction == "high":
        prediction = int(value >= threshold)

    else:
        raise ValueError("Invalid RMS direction")

    # Return diagnosis result
    return {
        "model": metadata["model"],
        "mean_rms": value,
        "threshold": threshold,
        "direction": direction,
        "prediction": prediction,
        "status": "Fault suspected" if prediction == 1 else "Normal"
    }