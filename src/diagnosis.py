from pathlib import Path
from time import perf_counter

from src.diagnostic_loader import load_diagnostic_waveform
from src.feature_extractor import extract_features_from_waveform

from src.model_inference import (
    load_lr_model,
    predict_lr,
    load_rms_model,
    predict_rms
)


# 1. Initialize diagnosis engine
class DiagnosisEngine:

    def __init__(self):

        start = perf_counter()

        # Load saved models only once
        self.lr_pipeline, self.lr_metadata = load_lr_model()
        self.rms_metadata = load_rms_model()

        self.model_loading_time_s = perf_counter() - start

    # 2. Diagnose a single CSV file
    def diagnose(self, path):

        start = perf_counter()

        path = Path(path)

        # Load and validate waveform
        waveform = load_diagnostic_waveform(path)

        loading_end = perf_counter()

        # Extract 17 features
        features = extract_features_from_waveform(waveform)

        feature_end = perf_counter()

        # Perform LR inference
        lr_result = predict_lr(
            features,
            self.lr_pipeline,
            self.lr_metadata
        )

        lr_end = perf_counter()

        # Perform RMS baseline inference
        rms_result = predict_rms(
            features,
            self.rms_metadata
        )

        rms_end = perf_counter()

        # Calculate processing times
        timing = {
            "csv_loading_s": loading_end - start,
            "feature_extraction_s": feature_end - loading_end,
            "lr_inference_s": lr_end - feature_end,
            "rms_inference_s": rms_end - lr_end,
            "total_diagnosis_s": rms_end - start
        }

        # Return integrated diagnosis result
        return {
            "file_name": path.name,
            "sample_count": len(waveform),
            "waveform": waveform,
            "features": features,
            "lr_result": lr_result,
            "rms_result": rms_result,
            "model_agreement": (
                lr_result["prediction"]
                == rms_result["prediction"]
            ),
            "timing": timing
        }