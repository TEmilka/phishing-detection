"""Error analysis of the selected model on the independent test set.

Saves:
- results/error_analysis.json : summary rates, errors by top-level domain
- results/error_examples.csv  : the most confident false positives and
                                false negatives (actual URLs)

Run after src.evaluate.
"""
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from src.features import TLD_EXTRACTOR


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"

SELECTED_MODEL = "svm_30000"
N_EXAMPLES = 15
MIN_TLD_RECORDS = 500


def tld_of(url):
    host = url.split("://", 1)[-1].split("/", 1)[0].split("?", 1)[0]
    suffix = TLD_EXTRACTOR(host.split(":")[0]).suffix
    return suffix or "(none)"


def main():
    with open(RESULTS / "test_metrics.json") as file:
        metrics = json.load(file)

    with open(RESULTS / "calibration_metrics.json") as file:
        threshold = json.load(file)[SELECTED_MODEL]["threshold"]

    test = pd.read_csv(ROOT / "data/processed/test.csv")
    pipeline = joblib.load(RESULTS / "models" / f"{SELECTED_MODEL}.joblib")

    test["score"] = pipeline.decision_function(test["URL"].to_numpy())
    test["prediction"] = (test["score"] >= threshold).astype(int)
    test["tld"] = test["URL"].map(tld_of)

    tn, fp, fn, tp = (metrics[key] for key in ["tn", "fp", "fn", "tp"])

    false_positives = test[(test["Label"] == 0) & (test["prediction"] == 1)]
    false_negatives = test[(test["Label"] == 1) & (test["prediction"] == 0)]

    # Errors by top-level domain (only TLDs with enough records)
    by_tld = []
    for tld, group in test.groupby("tld"):
        if len(group) < MIN_TLD_RECORDS:
            continue
        legit = group[group["Label"] == 0]
        phish = group[group["Label"] == 1]
        by_tld.append({
            "tld": tld,
            "records": int(len(group)),
            "phishing_ratio": float(group["Label"].mean()),
            "fpr": float(legit["prediction"].mean()) if len(legit) else None,
            "fnr": float(1 - phish["prediction"].mean()) if len(phish) else None,
        })
    by_tld.sort(key=lambda row: -row["records"])

    analysis = {
        "specificity": tn / (tn + fp),
        "false_negative_rate": fn / (fn + tp),
        "false_discovery_rate": fp / (fp + tp),
        "balanced_accuracy": (tn / (tn + fp) + tp / (tp + fn)) / 2,
        "total_errors": fp + fn,
        "error_rate": (fp + fn) / (tn + fp + fn + tp),
        "mean_length_false_negatives": float(false_negatives["URL"].str.len().mean()),
        "mean_length_true_positives": float(
            test[(test["Label"] == 1) & (test["prediction"] == 1)]["URL"].str.len().mean()
        ),
        "errors_by_tld": by_tld,
    }

    with open(RESULTS / "error_analysis.json", "w") as file:
        json.dump(analysis, file, indent=4)

    examples = pd.concat([
        false_positives.nlargest(N_EXAMPLES, "score").assign(error="false_positive"),
        false_negatives.nsmallest(N_EXAMPLES, "score").assign(error="false_negative"),
    ])
    examples[["error", "URL", "score", "tld"]].to_csv(
        RESULTS / "error_examples.csv", index=False
    )

    for name, value in analysis.items():
        if isinstance(value, float):
            print(f"{name}: {value:.4f}")

    print("\nErrors by TLD:")
    print(pd.DataFrame(by_tld).round(4).to_string(index=False))

    print("\nMost confident errors:")
    print(examples[["error", "URL", "score"]].to_string(index=False))


if __name__ == "__main__":
    main()
