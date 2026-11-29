import json
import time
from pathlib import Path

import joblib
import pandas as pd

from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC
from sklearn.naive_bayes import MultinomialNB

from src.features import URLFeatureExtractor
from src.train import calculate_metrics


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
MODELS = RESULTS / "models"


def main():
    train = pd.read_csv(ROOT / "data/processed/train.csv")
    val = pd.read_csv(ROOT / "data/processed/val.csv")

    X_train = train["URL"].to_numpy()
    y_train = train["Label"].to_numpy()
    X_val = val["URL"].to_numpy()
    y_val = val["Label"].to_numpy()

    results = {}

    for n_features in [10000, 30000]:
        print(f"\nExtracting {n_features} TF-IDF features", flush=True)

        start = time.perf_counter()

        extractor = URLFeatureExtractor(
            max_features=n_features
        )

        train_features = extractor.fit_transform(X_train)
        val_features = extractor.transform(X_val)

        print("Train shape:", train_features.shape)
        print("Validation shape:", val_features.shape)

        feature_time = time.perf_counter() - start

        classifiers = {
            "nb": MultinomialNB(alpha=0.01),
            "svm": LinearSVC(
                C=10.0,
                max_iter=10000,
                random_state=42
            )
        }

        for model_name, classifier in classifiers.items():
            name = f"{model_name}_{n_features}"

            print(f"\nTraining {name}", flush=True)

            start = time.perf_counter()

            classifier.fit(train_features, y_train)

            training_time = time.perf_counter() - start

            predictions = classifier.predict(val_features)

            metrics = calculate_metrics(
                y_val, predictions
            )

            metrics["max_features"] = n_features
            metrics["feature_time_seconds"] = feature_time
            metrics["training_time_seconds"] = training_time

            results[name] = metrics

            pipeline = Pipeline([
                ("features", extractor),
                ("classifier", classifier)
            ])

            joblib.dump(
                pipeline,
                MODELS / f"{name}.joblib"
            )

            print(f"Accuracy:  {metrics['accuracy']:.4f}")
            print(f"Precision: {metrics['precision']:.4f}")
            print(f"Recall:    {metrics['recall']:.4f}")
            print(f"F1:        {metrics['f1']:.4f}")
            print(f"FPR:       {metrics['fpr']:.4%}")

            with open(
                RESULTS / "extended_metrics.json", "w"
            ) as file:
                json.dump(results, file, indent=4)

        del train_features, val_features

    summary = pd.DataFrame.from_dict(
        results, orient="index"
    )

    summary.to_csv(RESULTS / "extended_metrics.csv")

    print("\nFinal comparison:")
    print(
        summary[
            ["accuracy", "precision", "recall", "f1", "fpr"]
        ].round(4)
    )


if __name__ == "__main__":
    main()
