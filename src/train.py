import json
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from sklearn.dummy import DummyClassifier
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)

from src.features import URLFeatureExtractor


ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data/processed"
RESULTS_DIR = ROOT / "results"
MODELS_DIR = RESULTS_DIR / "models"

RANDOM_STATE = 42


def calculate_metrics(y_true, y_pred):
    tn, fp, fn, tp = confusion_matrix(
        y_true, y_pred, labels=[0, 1]
    ).ravel()

    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(
            precision_score(y_true, y_pred, zero_division=0)
        ),
        "recall": float(
            recall_score(y_true, y_pred, zero_division=0)
        ),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "fpr": float(fp / (fp + tn)),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp)
    }


def select_features(matrix, mode):
    if mode == "structural":
        return matrix[:, -10:]

    if mode == "tfidf":
        return matrix[:, :-10]

    return matrix


def main():
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    train = pd.read_csv(DATA_DIR / "train.csv")
    val = pd.read_csv(DATA_DIR / "val.csv")

    X_train = train["URL"].to_numpy()
    y_train = train["Label"].to_numpy()

    X_val = val["URL"].to_numpy()
    y_val = val["Label"].to_numpy()

    print("Training records:", len(train))
    print("Validation records:", len(val))

    print("\nFitting feature extractor...")

    start = time.perf_counter()

    extractor = URLFeatureExtractor(max_features=1000)

    train_features = extractor.fit_transform(X_train)
    val_features = extractor.transform(X_val)

    feature_time = time.perf_counter() - start

    print("Train shape:", train_features.shape)
    print("Validation shape:", val_features.shape)

    assert np.all(train_features.data >= 0)
    assert np.all(val_features.data >= 0)

    joblib.dump(
        extractor,
        MODELS_DIR / "feature_extractor.joblib"
    )

    models = {
        "dummy": (
            DummyClassifier(strategy="most_frequent"),
            "combined"
        ),
        "nb_structural": (
            MultinomialNB(alpha=1.0),
            "structural"
        ),
        "nb_tfidf": (
            MultinomialNB(alpha=1.0),
            "tfidf"
        ),
        "nb_combined": (
            MultinomialNB(alpha=1.0),
            "combined"
        ),
        "svm_combined": (
            LinearSVC(
                C=1.0,
                random_state=RANDOM_STATE,
                max_iter=10000
            ),
            "combined"
        )
    }

    results = {}

    for name, (model, mode) in models.items():
        print(f"\nTraining: {name}")

        X_train_selected = select_features(
            train_features, mode
        )

        X_val_selected = select_features(
            val_features, mode
        )

        start = time.perf_counter()

        model.fit(X_train_selected, y_train)

        training_time = time.perf_counter() - start

        start = time.perf_counter()

        predictions = model.predict(X_val_selected)

        prediction_time = time.perf_counter() - start

        metrics = calculate_metrics(
            y_val, predictions
        )

        metrics["training_time_seconds"] = training_time
        metrics["prediction_time_seconds"] = prediction_time
        metrics["feature_mode"] = mode

        results[name] = metrics

        joblib.dump(
            {"model": model, "feature_mode": mode},
            MODELS_DIR / f"{name}.joblib"
        )

        print(f"Accuracy:  {metrics['accuracy']:.4f}")
        print(f"Precision: {metrics['precision']:.4f}")
        print(f"Recall:    {metrics['recall']:.4f}")
        print(f"F1:        {metrics['f1']:.4f}")
        print(f"FPR:       {metrics['fpr']:.2%}")
        print(f"Train time: {training_time:.3f} s")

    with open(
        RESULTS_DIR / "baseline_metrics.json", "w"
    ) as file:
        json.dump(
            {
                "feature_extraction_time_seconds": feature_time,
                "models": results
            },
            file,
            indent=4
        )

    summary = pd.DataFrame.from_dict(
        results, orient="index"
    )

    summary.index.name = "model"

    summary.to_csv(
        RESULTS_DIR / "baseline_metrics.csv"
    )

    print("\nValidation results:")
    print(
        summary[
            ["accuracy", "precision", "recall", "f1", "fpr"]
        ].round(4).to_string()
    )

    print("\nTraining completed successfully.")


if __name__ == "__main__":
    main()
