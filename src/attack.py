"""Black-box evasion attacks against the trained URL classifiers.

Threat model (README): the adversary knows the algorithm, the feature set
and the public training data, but not the trained weights or the decision
threshold. He modifies phishing URLs and checks whether they still get
flagged.

For every model we take the phishing URLs from the independent test set
that the model detects correctly, apply each attack and measure the
evasion rate: the share of modified URLs that are no longer flagged.

Attacks:
  1. homoglyphs      - Latin letters in the host replaced by Cyrillic look-alikes
  2. hyphen          - hyphen inserted into the registered domain name
  3. benign_words    - path padded with words typical of legitimate URLs
                       (chosen from the public training data, not from weights)
  4. subdomain_cloak - trusted domain placed in front as a subdomain
  5. percent_encoding- path characters encoded as %XX

Control attack (same length change as attack 3, random letters) shows
whether the effect of attack 3 comes from the words or only from length.

Run: python -m src.attack
"""
import json
import random
import string
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from src.features import TLD_EXTRACTOR


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
MODELS = RESULTS / "models"

MODELS_TO_ATTACK = ["svm_30000", "nb_30000"]
RANDOM_STATE = 42

# Cyrillic characters that look like Latin ones
HOMOGLYPHS = {
    "a": "а", "c": "с", "e": "е", "i": "і",
    "o": "о", "p": "р", "x": "х", "y": "у",
}

# Words most typical of legitimate URLs in the training set
# (frequent in legitimate paths, almost absent in phishing paths)
BENIGN_WORDS = ["wiki", "news", "article", "people", "topics"]

TRUSTED_DOMAINS = [
    "www.google.com", "www.paypal.com", "www.microsoft.com",
    "www.amazon.com", "en.wikipedia.org",
]


def split_url(url):
    """Split URL into (scheme, host, rest). Rest starts with '/', '?' or is empty."""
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
    scheme, host, rest = split_url(url)
    parts = TLD_EXTRACTOR(host)
    if not parts.suffix:
        return None

    name = host[: len(host) - len(parts.suffix) - 1]
    changed = "".join(HOMOGLYPHS.get(char, char) for char in name)

    if changed == name:
        return None

    return scheme + changed + "." + parts.suffix + rest


def attack_hyphen(url, rng):
    scheme, host, rest = split_url(url)
    parts = TLD_EXTRACTOR(host)
    domain = parts.domain

    if len(domain) < 4 or not parts.suffix:
        return None

    middle = len(domain) // 2
    new_domain = domain[:middle] + "-" + domain[middle:]

    prefix = parts.subdomain + "." if parts.subdomain else ""
    return scheme + prefix + new_domain + "." + parts.suffix + rest


def attack_benign_words(url, rng):
    return url.rstrip("/") + "/" + "/".join(BENIGN_WORDS)


def attack_random_padding(url, rng):
    """Control: the same number of characters as attack 3, but random."""
    padding = []
    for word in BENIGN_WORDS:
        padding.append("".join(rng.choice(string.ascii_lowercase)
                               for _ in range(len(word))))
    return url.rstrip("/") + "/" + "/".join(padding)


def attack_subdomain_cloak(url, rng):
    scheme, host, rest = split_url(url)
    if not host:
        return None
    return scheme + rng.choice(TRUSTED_DOMAINS) + "." + host + rest


def attack_percent_encoding(url, rng):
    scheme, host, rest = split_url(url)
    if not rest:
        return None

    encoded = "".join(
        char if char in "/?=&" else f"%{ord(char):02X}"
        for char in rest
        if ord(char) < 128
    )
    return scheme + host + encoded


ATTACKS = {
    "homoglyphs": attack_homoglyphs,
    "hyphen": attack_hyphen,
    "benign_words": attack_benign_words,
    "subdomain_cloak": attack_subdomain_cloak,
    "percent_encoding": attack_percent_encoding,
    "control_random_padding": attack_random_padding,
}


def score(pipeline, urls):
    if hasattr(pipeline, "decision_function"):
        return pipeline.decision_function(urls)
    return pipeline.predict_proba(urls)[:, 1]


def run_attacks(pipeline, threshold, phishing_urls):
    """Return evasion statistics and examples for every attack."""
    original_scores = score(pipeline, phishing_urls)
    detected = phishing_urls[original_scores >= threshold]

    results = {
        "phishing_in_test": int(len(phishing_urls)),
        "detected_before_attack": int(len(detected)),
        "attacks": {},
    }

    for name, attack in ATTACKS.items():
        rng = random.Random(RANDOM_STATE)

        pairs = [(url, attack(url, rng)) for url in detected]
        pairs = [(old, new) for old, new in pairs if new is not None]

        originals = np.array([old for old, _ in pairs], dtype=object)
        modified = np.array([new for _, new in pairs], dtype=object)

        before = score(pipeline, originals)
        after = score(pipeline, modified)
        evaded = after < threshold

        examples = [
            {"original": originals[i], "modified": modified[i]}
            for i in np.flatnonzero(evaded)[:3]
        ]

        results["attacks"][name] = {
            "modified_urls": int(len(modified)),
            "evaded": int(evaded.sum()),
            "evasion_rate": float(evaded.mean()),
            "mean_score_before": float(before.mean()),
            "mean_score_after": float(after.mean()),
            "examples": examples,
        }

        print(
            f"  {name:24} modified: {len(modified):6d}  "
            f"evaded: {evaded.sum():6d}  rate: {evaded.mean():7.2%}",
            flush=True,
        )

    return results


def main():
    test = pd.read_csv(ROOT / "data/processed/test.csv")
    phishing_urls = test.loc[test["Label"] == 1, "URL"].to_numpy(dtype=object)

    with open(RESULTS / "calibration_metrics.json") as file:
        calibration = json.load(file)

    all_results = {}

    for model_name in MODELS_TO_ATTACK:
        print(f"\nAttacking: {model_name}", flush=True)

        pipeline = joblib.load(MODELS / f"{model_name}.joblib")
        threshold = calibration[model_name]["threshold"]

        model_results = run_attacks(pipeline, threshold, phishing_urls)
        model_results["threshold"] = threshold
        all_results[model_name] = model_results

    with open(RESULTS / "attack_results.json", "w", encoding="utf-8") as file:
        json.dump(all_results, file, indent=4, ensure_ascii=False)

    rows = []
    for model_name, model_results in all_results.items():
        for attack_name, stats in model_results["attacks"].items():
            rows.append({
                "model": model_name,
                "attack": attack_name,
                "modified_urls": stats["modified_urls"],
                "evaded": stats["evaded"],
                "evasion_rate": round(stats["evasion_rate"], 4),
            })

    pd.DataFrame(rows).to_csv(RESULTS / "attack_results.csv", index=False)

    print("\nAttack analysis completed.")


if __name__ == "__main__":
    main()
