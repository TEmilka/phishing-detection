import json
from pathlib import Path

import joblib
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.metrics import (
    ConfusionMatrixDisplay,
    RocCurveDisplay,
    PrecisionRecallDisplay,
    roc_auc_score,
    average_precision_score
)

from src.train import calculate_metrics


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
FIGURES = RESULTS / "figures"

SELECTED_MODEL = "svm_30000"


def main():
    FIGURES.mkdir(parents=True, exist_ok=True)

    test = pd.read_csv(ROOT / "data/processed/test.csv")

    X_test = test["URL"].to_numpy()
    y_test = test["Label"].to_numpy()

    pipeline = joblib.load(
        RESULTS / "models" / f"{SELECTED_MODEL}.joblib"
    )

    with open(RESULTS / "calibration_metrics.json") as file:
        calibration = json.load(file)

    threshold = calibration[SELECTED_MODEL]["threshold"]

    print("Selected model:", SELECTED_MODEL)
    print("Test records:", len(test))
    print("Evaluating independent test set...", flush=True)

    scores = pipeline.decision_function(X_test)
    predictions = (scores >= threshold).astype(int)

    metrics = calculate_metrics(y_test, predictions)

    metrics["model"] = SELECTED_MODEL
    metrics["test_records"] = len(test)
    metrics["roc_auc"] = float(
        roc_auc_score(y_test, scores)
    )
    metrics["average_precision"] = float(
        average_precision_score(y_test, scores)
    )

    metrics["f1_criterion_met"] = metrics["f1"] > 0.92
    metrics["fpr_criterion_met"] = metrics["fpr"] < 0.02

    metrics["criteria_met"] = (
        metrics["f1_criterion_met"]
        and metrics["fpr_criterion_met"]
    )

    with open(RESULTS / "test_metrics.json", "w") as file:
        json.dump(metrics, file, indent=4)

    # Confusion matrix
    fig, ax = plt.subplots(figsize=(7, 6))

    ConfusionMatrixDisplay.from_predictions(
        y_test,
        predictions,
        display_labels=["Legitimate", "Phishing"],
        cmap="Blues",
        values_format="d",
        ax=ax
    )

    ax.set_title("Confusion matrix - independent test set")
    fig.tight_layout()
    fig.savefig(FIGURES / "test_confusion_matrix.png", dpi=300)
    plt.close(fig)

    # ROC curve
    fig, ax = plt.subplots(figsize=(7, 6))

    RocCurveDisplay.from_predictions(
        y_test, scores, ax=ax
    )

    ax.plot([0, 1], [0, 1], "--", color="gray")
    ax.set_title("ROC curve - independent test set")
    fig.tight_layout()
    fig.savefig(FIGURES / "test_roc_curve.png", dpi=300)
    plt.close(fig)

    # Precision-recall curve
    fig, ax = plt.subplots(figsize=(7, 6))

    PrecisionRecallDisplay.from_predictions(
        y_test, scores, ax=ax
    )

    ax.set_title("Precision-recall curve - independent test set")
    fig.tight_layout()
    fig.savefig(FIGURES / "test_pr_curve.png", dpi=300)
    plt.close(fig)

    print("\nFinal test results:")
    print(json.dumps(metrics, indent=4))

    print("\nEvaluation completed successfully.")


if __name__ == "__main__":
    main()
