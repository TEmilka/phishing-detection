import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"


def main():
    with open(RESULTS / "test_metrics.json") as file:
        metrics = json.load(file)

    tn = metrics["tn"]
    fp = metrics["fp"]
    fn = metrics["fn"]
    tp = metrics["tp"]

    analysis = {
        "specificity": tn / (tn + fp),
        "false_negative_rate": fn / (fn + tp),
        "false_discovery_rate": fp / (fp + tp),
        "balanced_accuracy": (
            tn / (tn + fp) +
            tp / (tp + fn)
        ) / 2,
        "total_errors": fp + fn,
        "error_rate": (fp + fn) / (tn + fp + fn + tp)
    }

    with open(RESULTS / "error_analysis.json", "w") as file:
        json.dump(analysis, file, indent=4)

    for name, value in analysis.items():
        print(f"{name}: {value:.4f}")


if __name__ == "__main__":
    main()
