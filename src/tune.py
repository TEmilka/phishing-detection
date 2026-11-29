import json
import time
from pathlib import Path

import joblib
import pandas as pd

from sklearn.pipeline import Pipeline
from sklearn.model_selection import (
    GridSearchCV,
    StratifiedGroupKFold
)
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC

from src.features import URLFeatureExtractor
from src.train import calculate_metrics


ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data/processed"
RESULTS_DIR = ROOT / "results"
MODELS_DIR = RESULTS_DIR / "models"


def main():
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    train = pd.read_csv(DATA_DIR / "train.csv")
    val = pd.read_csv(DATA_DIR / "val.csv")

    X_train = train["URL"].to_numpy()
    y_train = train["Label"].to_numpy()
    groups = train["Domain"].to_numpy()

    X_val = val["URL"].to_numpy()
    y_val = val["Label"].to_numpy()

    cv = StratifiedGroupKFold(
        n_splits=5,
        shuffle=True,
        random_state=42
    )

    configurations = {
        "nb_tuned": (
            MultinomialNB(),
            {
                "classifier__alpha": [
                    0.01, 0.1, 0.5, 1.0
                ]
            }
        ),
        "svm_tuned": (
            LinearSVC(
                random_state=42,
                max_iter=10000
            ),
            {
                "classifier__C": [
                    0.1, 1.0, 10.0
                ]
            }
        )
    }

    results = {}

    for name, (classifier, params) in configurations.items():
        print(f"\nOptimizing: {name}", flush=True)

        pipeline = Pipeline([
            (
                "features",
                URLFeatureExtractor(max_features=1000)
            ),
            ("classifier", classifier)
        ])

        search = GridSearchCV(
            estimator=pipeline,
            param_grid=params,
            scoring="f1",
            cv=cv,
            n_jobs=1,
            verbose=2,
            refit=True
        )

        start = time.perf_counter()

        search.fit(
            X_train,
            y_train,
            groups=groups
        )

        elapsed = time.perf_counter() - start

        predictions = search.predict(X_val)

        metrics = calculate_metrics(
            y_val,
            predictions
        )

        metrics["best_parameters"] = search.best_params_
        metrics["cv_f1"] = float(search.best_score_)
        metrics["search_time_seconds"] = elapsed

        results[name] = metrics

        joblib.dump(
            search.best_estimator_,
            MODELS_DIR / f"{name}.joblib"
        )

        pd.DataFrame(search.cv_results_).to_csv(
            RESULTS_DIR / f"{name}_cv_results.csv",
            index=False
        )

        print("Best parameters:", search.best_params_)
        print("Mean CV F1:", search.best_score_)
        print("Validation F1:", metrics["f1"])
        print("Validation FPR:", metrics["fpr"])
        print("Elapsed seconds:", elapsed)

    with open(
        RESULTS_DIR / "tuning_metrics.json", "w"
    ) as file:
        json.dump(results, file, indent=4)

    print("\nHyperparameter tuning completed.")


if __name__ == "__main__":
    main()
