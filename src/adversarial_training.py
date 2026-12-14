"""Adversarial training: retrain the selected model with attacked URLs.

Every phishing URL in the training set gets one modified copy, made with
a randomly chosen attack from src.attack. The model is trained on the
original training set plus these copies, the threshold is chosen again
on the clean validation set (FPR < 2%), and then:
  - clean test metrics are compared with the original model,
  - all attacks are run again on the test set.

To check that the model did not just memorise the exact padding words,
the evaluation also uses a variant of attack 3 with different words
(benign_words_alt) that never appear in the augmented training data.

Run: python -m src.adversarial_training (after src.attack)
"""
import json
import random
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from sklearn.metrics import roc_curve
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

from src import attack
from src.features import URLFeatureExtractor
from src.train import calculate_metrics


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
MODELS = RESULTS / "models"

RANDOM_STATE = 42
MAX_FPR = 0.02

TRAINING_ATTACKS = [
    "homoglyphs", "hyphen", "benign_words",
    "subdomain_cloak", "percent_encoding",
]

ALT_WORDS = ["watch", "sports", "story", "music", "city"]


def attack_benign_words_alt(url, rng):
    return url.rstrip("/") + "/" + "/".join(ALT_WORDS)


def augment(urls, rng):
    augmented = []
    for url in urls:
        name = rng.choice(TRAINING_ATTACKS)
        modified = attack.ATTACKS[name](url, rng)
        if modified is not None:
            augmented.append(modified)
    return augmented


def choose_threshold(y_true, scores):
    fpr, tpr, thresholds = roc_curve(y_true, scores, drop_intermediate=False)

    positives = np.sum(y_true == 1)
    negatives = np.sum(y_true == 0)
    tp = tpr * positives
    fp = fpr * negatives
    fn = positives - tp
    f1 = 2 * tp / np.maximum(2 * tp + fp + fn, 1)

    valid = np.flatnonzero((fpr < MAX_FPR) & np.isfinite(thresholds))
    best = valid[np.argmax(f1[valid])]
    return float(thresholds[best])


def main():
    rng = random.Random(RANDOM_STATE)

    train = pd.read_csv(ROOT / "data/processed/train.csv")
    val = pd.read_csv(ROOT / "data/processed/val.csv")
    test = pd.read_csv(ROOT / "data/processed/test.csv")

    train_phishing = train.loc[train["Label"] == 1, "URL"].tolist()
    augmented = augment(train_phishing, rng)

    X_train = np.concatenate([
        train["URL"].to_numpy(dtype=object),
        np.array(augmented, dtype=object),
    ])
    y_train = np.concatenate([
        train["Label"].to_numpy(),
        np.ones(len(augmented), dtype=int),
    ])

    print("Original training records:", len(train))
    print("Added attacked URLs:", len(augmented), flush=True)

    pipeline = Pipeline([
        ("features", URLFeatureExtractor(max_features=30000)),
        ("classifier", LinearSVC(
            C=10.0, max_iter=10000, random_state=RANDOM_STATE
        )),
    ])

    print("Training adversarial model...", flush=True)
    pipeline.fit(X_train, y_train)

    joblib.dump(pipeline, MODELS / "svm_30000_adversarial.joblib")

    val_scores = pipeline.decision_function(val["URL"].to_numpy())
    threshold = choose_threshold(val["Label"].to_numpy(), val_scores)

    test_scores = pipeline.decision_function(test["URL"].to_numpy())
    clean_metrics = calculate_metrics(
        test["Label"].to_numpy(),
        (test_scores >= threshold).astype(int),
    )

    with open(RESULTS / "test_metrics.json") as file:
        original_metrics = json.load(file)

    print("\nClean test set (original -> adversarial):")
    for key in ["precision", "recall", "f1", "fpr"]:
        print(f"  {key:10} {original_metrics[key]:.4f} -> {clean_metrics[key]:.4f}")

    print("\nAttacks on adversarially trained model:", flush=True)
    attack.ATTACKS["benign_words_alt"] = attack_benign_words_alt

    phishing_urls = test.loc[test["Label"] == 1, "URL"].to_numpy(dtype=object)
    attack_results = attack.run_attacks(pipeline, threshold, phishing_urls)

    # The same alternative-words attack against the original model,
    # for a fair before/after comparison
    print("\nAlternative words against the original model:", flush=True)
    original_pipeline = joblib.load(MODELS / "svm_30000.joblib")
    with open(RESULTS / "calibration_metrics.json") as file:
        original_threshold = json.load(file)["svm_30000"]["threshold"]

    all_attacks = attack.ATTACKS
    attack.ATTACKS = {"benign_words_alt": attack_benign_words_alt}
    original_alt = attack.run_attacks(
        original_pipeline, original_threshold, phishing_urls
    )["attacks"]["benign_words_alt"]
    attack.ATTACKS = all_attacks

    output = {
        "added_attacked_urls": len(augmented),
        "threshold": threshold,
        "clean_test_original": {
            key: original_metrics[key]
            for key in ["accuracy", "precision", "recall", "f1", "fpr"]
        },
        "clean_test_adversarial": clean_metrics,
        "attacks": attack_results,
        "original_model_benign_words_alt": original_alt,
    }

    with open(RESULTS / "adversarial_results.json", "w", encoding="utf-8") as file:
        json.dump(output, file, indent=4, ensure_ascii=False)

    print("\nAdversarial training completed.")


if __name__ == "__main__":
    main()
