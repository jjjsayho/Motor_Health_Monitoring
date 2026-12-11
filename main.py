import argparse
import sys

from src.diagnosis import DiagnosisEngine


# 1. Print diagnosis results
def print_result(result):

    lr = result["lr_result"]
    rms = result["rms_result"]
    features = result["features"]
    timing = result["timing"]

    print("\n===== MOTOR HEALTH DIAGNOSIS =====")
    print(f"File: {result['file_name']}")
    print(f"Samples: {result['sample_count']}")
    print(f"Feature count: {len(features)}")

    print("\n===== AI DIAGNOSIS =====")
    print(f"Model: {lr['model']}")
    print(f"Status: {lr['status']}")
    print(f"Fault score: {lr['score']:.6f}")
    print(f"Threshold: {lr['threshold']:.6f}")

    print("\n===== RMS BASELINE =====")
    print(f"Status: {rms['status']}")
    print(f"Mean RMS: {rms['mean_rms']:.6f}")
    print(f"Threshold: {rms['threshold']:.6f}")
    print(f"Direction: {rms['direction']}")
    print(f"Model agreement: {result['model_agreement']}")

    print("\n===== KEY FEATURES =====")
    print(f"RMS R: {features['rms_R']:.6f}")
    print(f"RMS S: {features['rms_S']:.6f}")
    print(f"RMS T: {features['rms_T']:.6f}")
    print(f"Mean RMS: {features['mean_rms']:.6f}")
    print(f"RMS deviation: {features['rms_deviation']:.6f} %")
    print(f"Dominant frequency: {features['dominant_freq']:.2f} Hz")
    print(f"60 Hz band ratio: {features['band_60_power_ratio']:.6f} %")
    print(f"Odd harmonic ratio: {features['odd_harmonic_power_ratio']:.6f} %")
    print("Current values use the original recorded scale.")

    print("\n===== PROCESSING TIME =====")

    for name, value in timing.items():
        print(f"{name}: {value * 1000:.3f} ms")


# 2. Main CLI entry point
def main():

    parser = argparse.ArgumentParser(
        description="Three-phase current-based motor health diagnosis"
    )

    parser.add_argument(
        "csv_path",
        help="Path to the input CSV file"
    )

    args = parser.parse_args()

    try:

        # Initialize saved models
        engine = DiagnosisEngine()

        # Diagnose input CSV
        result = engine.diagnose(args.csv_path)

        # Print diagnosis
        print_result(result)

        print(
            f"\nModel loading: "
            f"{engine.model_loading_time_s * 1000:.3f} ms"
        )

        print("\nDIAGNOSIS COMPLETE")

        return 0

    except Exception as error:

        print(
            f"\nDIAGNOSIS ERROR: {error}",
            file=sys.stderr
        )

        return 1


# 3. Run program
if __name__ == "__main__":
    sys.exit(main())