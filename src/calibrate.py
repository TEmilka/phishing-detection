import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from sklearn.metrics import roc_curve

from src.train import calculate_metrics


ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = ROOT / "results"
MODELS_DIR = RESULTS_DIR / "models"

MAX_FPR = 0.02


def main():
    val = pd.read_csv(ROOT / "data/processed/val.csv")

    X_val = val["URL"].to_numpy()
    y_val = val["Label"].to_numpy()

    results = {}

    for name in [
        "nb_tuned",
        "svm_tuned",
        "nb_10000",
        "svm_10000",
        "nb_30000",
        "svm_30000"
    ]:
        print(f"\nEvaluating: {name}", flush=True)

        pipeline = joblib.load(
            MODELS_DIR / f"{name}.joblib"
        )

        if hasattr(pipeline, "decision_function"):
            scores = pipeline.decision_function(X_val)
        else:
            scores = pipeline.predict_proba(X_val)[:, 1]

        fpr, tpr, thresholds = roc_curve(
            y_val, scores, drop_intermediate=False
        )

        positives = np.sum(y_val == 1)
        negatives = np.sum(y_val == 0)

        tp = tpr * positives
        fp = fpr * negatives
        fn = positives - tp

        f1 = np.divide(
            2 * tp,
            2 * tp + fp + fn,
            out=np.zeros_like(tp),
            where=(2 * tp + fp + fn) > 0
        )

        valid = np.flatnonzero(
            (fpr < MAX_FPR) &
            np.isfinite(thresholds)
        )

        if len(valid) == 0:
            print("No feasible threshold.")
            continue

        best = valid[np.argmax(f1[valid])]
        threshold = float(thresholds[best])

        predictions = (
            scores >= threshold
        ).astype(int)

        metrics = calculate_metrics(
            y_val, predictions
        )

        metrics["threshold"] = threshold
        metrics["criteria_met"] = bool(
            metrics["f1"] > 0.92
            and metrics["fpr"] < 0.02
        )

        results[name] = metrics

        print(f"Accuracy:  {metrics['accuracy']:.4f}")
        print(f"Precision: {metrics['precision']:.4f}")
        print(f"Recall:    {metrics['recall']:.4f}")
        print(f"F1:        {metrics['f1']:.4f}")
        print(f"FPR:       {metrics['fpr']:.2%}")
        print("Criteria met:", metrics["criteria_met"])

    with open(
        RESULTS_DIR / "calibration_metrics.json", "w"
    ) as file:
        json.dump(results, file, indent=4)

    print("\nCalibration completed successfully.")


if __name__ == "__main__":
    main()
