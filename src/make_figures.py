"""Generate comparison figures and tables from saved JSON results.

Creates:
- results/figures/baseline_comparison.png      (from baseline_metrics.json)
- results/figures/feature_count_comparison.png (from baseline_metrics.json
                                                and extended_metrics.json)
- results/calibration_comparison.csv           (from calibration_metrics.json)

Run after src.train, src.extended_features and src.calibrate.
"""
import json
from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
FIGURES = RESULTS / "figures"

TARGET_F1 = 0.92


def load_json(name):
    with open(RESULTS / name) as file:
        return json.load(file)


def baseline_comparison():
    baseline = load_json("baseline_metrics.json")["models"]
    summary = pd.DataFrame.from_dict(baseline, orient="index")

    fig, ax = plt.subplots(figsize=(11, 6))

    summary[["precision", "recall", "f1"]].plot.bar(ax=ax, rot=20)

    ax.set_title("Baseline classifiers - validation results")
    ax.set_xlabel("Model")
    ax.set_ylabel("Score")
    ax.set_ylim(0, 1.05)
    ax.grid(axis="y", alpha=0.3)
    ax.set_axisbelow(True)

    fig.tight_layout()
    fig.savefig(FIGURES / "baseline_comparison.png", dpi=300)
    plt.close(fig)


def feature_count_comparison():
    baseline = load_json("baseline_metrics.json")["models"]
    extended = load_json("extended_metrics.json")

    # 1000 features: baseline models from src.train (max_features=1000)
    sizes = [1000, 10000, 30000]

    nb_f1 = [
        baseline["nb_combined"]["f1"],
        extended["nb_10000"]["f1"],
        extended["nb_30000"]["f1"],
    ]

    svm_f1 = [
        baseline["svm_combined"]["f1"],
        extended["svm_10000"]["f1"],
        extended["svm_30000"]["f1"],
    ]

    fig, ax = plt.subplots(figsize=(9, 5))

    ax.plot(sizes, nb_f1, "o-", linewidth=2, label="Naive Bayes")
    ax.plot(sizes, svm_f1, "o-", linewidth=2, label="LinearSVC")
    ax.axhline(TARGET_F1, color="red", linestyle="--", label="Target F1")

    ax.set_title("Impact of TF-IDF vocabulary size")
    ax.set_xlabel("Number of TF-IDF features")
    ax.set_ylabel("F1-score")
    ax.set_ylim(0.6, 1.0)
    ax.grid(alpha=0.3)
    ax.legend()

    fig.tight_layout()
    fig.savefig(FIGURES / "feature_count_comparison.png", dpi=300)
    plt.close(fig)


def calibration_comparison():
    calibration = load_json("calibration_metrics.json")
    summary = pd.DataFrame.from_dict(calibration, orient="index")
    summary.to_csv(RESULTS / "calibration_comparison.csv")


def main():
    FIGURES.mkdir(parents=True, exist_ok=True)

    baseline_comparison()
    feature_count_comparison()
    calibration_comparison()

    print("Figures and tables generated.")


if __name__ == "__main__":
    main()
