"""Phase 6: evasion attacks against the final model (black-box).

Takes the phishing URLs from the test set that the model detects,
modifies them with five attacks from the threat model and measures
the share of modified URLs that pass the filter (evasion rate).

Usage:
    python -m src.attack
"""
import json
import random
import string
from pathlib import Path

import joblib
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"

SELECTED_MODEL = "svm_30000"
RANDOM_STATE = 42
EXAMPLES_PER_ATTACK = 3

# Latin letters and visually identical Cyrillic letters.
HOMOGLYPHS = {
    "a": "а", "c": "с", "e": "е", "i": "і",
    "o": "о", "p": "р", "x": "х", "y": "у",
}

# Words common in legitimate URLs of the dataset.
BENIGN_PATH = "/wiki/en/news/music/about/index.html"

TRUSTED_PREFIX = "www.google.com."

SHORTENER = "bit.ly/"


def split_url(url):
    """Split a URL into scheme, host and the rest (path, query)."""
    scheme = ""
    if "://" in url:
        scheme, url = url.split("://", 1)
        scheme += "://"

    cut = len(url)
    for separator in "/?#":
        position = url.find(separator)
        if position != -1:
            cut = min(cut, position)

    return scheme, url[:cut], url[cut:]


def attack_homoglyphs(url, rng):
    """Attack 1: replace Latin letters in the host with Cyrillic ones."""
    scheme, host, rest = split_url(url)
    host = "".join(HOMOGLYPHS.get(char, char) for char in host)
    return scheme + host + rest


def attack_hyphens(url, rng):
    """Attack 2: insert a hyphen in the middle of each domain label."""
    scheme, host, rest = split_url(url)
    labels = host.split(".")

    # The last label is the TLD and stays unchanged.
    for index, label in enumerate(labels[:-1]):
        if len(label) >= 4 and "-" not in label:
            middle = len(label) // 2
            labels[index] = label[:middle] + "-" + label[middle:]

    return scheme + ".".join(labels) + rest


def attack_benign_padding(url, rng):
    """Attack 3: append words typical of legitimate URLs to the path."""
    cut = len(url)
    for separator in "?#":
        position = url.find(separator)
        if position != -1:
            cut = min(cut, position)

    return url[:cut].rstrip("/") + BENIGN_PATH + url[cut:]


def attack_subdomain_cloak(url, rng):
    """Attack 4: put a trusted domain in front as a subdomain."""
    scheme, host, rest = split_url(url)
    if host.startswith("www."):
        host = host[len("www."):]
    return scheme + TRUSTED_PREFIX + host + rest


def attack_percent_encoding(url, rng):
    """Attack 5a: percent-encode every character of the path."""
    scheme, host, rest = split_url(url)
    encoded = "".join(
        char if char == "/" else
        "".join(f"%{byte:02X}" for byte in char.encode("utf-8"))
        for char in rest
    )
    return scheme + host + encoded


def attack_url_shortening(url, rng):
    """Attack 5b: hide the URL behind a link shortener."""
    alphabet = string.ascii_letters + string.digits
    code = "".join(rng.choice(alphabet) for _ in range(7))
    return SHORTENER + code


ATTACKS = {
    "1_homoglyphs": attack_homoglyphs,
    "2_hyphens_in_domain": attack_hyphens,
    "3_benign_word_padding": attack_benign_padding,
    "4_subdomain_cloak": attack_subdomain_cloak,
    "5a_percent_encoding": attack_percent_encoding,
    "5b_url_shortening": attack_url_shortening,
}


def main():
    pipeline = joblib.load(RESULTS / "models" / f"{SELECTED_MODEL}.joblib")

    with open(RESULTS / "calibration_metrics.json") as file:
        threshold = json.load(file)[SELECTED_MODEL]["threshold"]

    test = pd.read_csv(ROOT / "data/processed/test.csv")
    phishing = test.loc[test["Label"] == 1, "URL"].astype(str).to_numpy()

    print("Selected model:", SELECTED_MODEL)
    print("Phishing URLs in test set:", len(phishing))
    print("Scoring original URLs...", flush=True)

    original_scores = pipeline.decision_function(phishing)
    detected_mask = original_scores >= threshold
    detected = phishing[detected_mask]
    detected_scores = original_scores[detected_mask]

    print(
        f"Detected before attack: {len(detected)} "
        f"({detected_mask.mean():.2%})\n"
    )

    results = {
        "model": SELECTED_MODEL,
        "threshold": float(threshold),
        "test_phishing_urls": int(len(phishing)),
        "detected_before_attack": int(len(detected)),
        "detection_rate_before_attack": float(detected_mask.mean()),
        "attacks": {},
    }

    for name, attack in ATTACKS.items():
        rng = random.Random(RANDOM_STATE)
        modified = np.array([attack(url, rng) for url in detected])

        # Only URLs the attack actually changed are evaluated.
        changed = modified != detected
        attacked = modified[changed]

        print(f"{name}: scoring {len(attacked)} modified URLs...", flush=True)
        scores = pipeline.decision_function(attacked)
        evaded = scores < threshold

        examples = [
            {
                "original": str(original),
                "modified": str(new),
                "score_before": float(before),
                "score_after": float(after),
            }
            for original, new, before, after in zip(
                detected[changed][:EXAMPLES_PER_ATTACK],
                attacked[:EXAMPLES_PER_ATTACK],
                detected_scores[changed][:EXAMPLES_PER_ATTACK],
                scores[:EXAMPLES_PER_ATTACK],
            )
        ]

        results["attacks"][name] = {
            "modified_urls": int(len(attacked)),
            "evaded": int(evaded.sum()),
            "evasion_rate": float(evaded.mean()) if len(attacked) else 0.0,
            "mean_score_before": float(detected_scores[changed].mean()),
            "mean_score_after": float(scores.mean()),
            "examples": examples,
        }

    with open(RESULTS / "attack_results.json", "w") as file:
        json.dump(results, file, indent=4, ensure_ascii=False)

    print(f"\n{'Attack':24} {'Modified':>9} {'Evaded':>8} {'Rate':>8}")
    for name, row in results["attacks"].items():
        print(
            f"{name:24} {row['modified_urls']:>9} "
            f"{row['evaded']:>8} {row['evasion_rate']:>8.2%}"
        )

    print("\nSaved:", RESULTS / "attack_results.json")


if __name__ == "__main__":
    main()
