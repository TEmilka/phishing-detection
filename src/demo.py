"""Live demo: classify URLs with the final model.

Usage:
    python -m src.demo "google.com" "paypal-login.verify.xyz/signin"
    python -m src.demo            # interactive mode, empty line to quit
"""
import json
import sys
from pathlib import Path

import joblib

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
SELECTED_MODEL = "svm_30000"


def load_model():
    pipeline = joblib.load(RESULTS / "models" / f"{SELECTED_MODEL}.joblib")
    with open(RESULTS / "calibration_metrics.json") as file:
        threshold = json.load(file)[SELECTED_MODEL]["threshold"]
    return pipeline, threshold


def classify(pipeline, threshold, url):
    score = pipeline.decision_function([url])[0]
    label = "PHISHING" if score >= threshold else "legit"
    print(f"{label:9} score={score:+.2f} (threshold {threshold:+.2f})  {url}")


def main():
    pipeline, threshold = load_model()
    print(f"Model: {SELECTED_MODEL}\n")

    if len(sys.argv) > 1:
        for url in sys.argv[1:]:
            classify(pipeline, threshold, url)
        return

    while True:
        try:
            url = input("URL> ").strip()
        except (KeyboardInterrupt, EOFError):
            print()
            break
        if not url:
            break
        classify(pipeline, threshold, url)


if __name__ == "__main__":
    main()
