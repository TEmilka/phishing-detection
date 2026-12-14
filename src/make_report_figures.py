"""Generate figures for the report (full text width, one-column layout).

Creates in report/figures/:
- fig_vocabulary.png  - F1 vs number of TF-IDF features (validation)
- fig_roc_pr.png      - ROC and precision-recall curves (test set)
- fig_attacks.png     - evasion rate of each attack, SVM vs Naive Bayes
- fig_adversarial.png - evasion rate before and after adversarial training
- fig_pipeline.png    - diagram of the processing pipeline

Run after src.evaluate, src.attack and src.adversarial_training.
"""
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.metrics import roc_curve, precision_recall_curve, auc


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
FIGURES = ROOT / "report" / "figures"

BLUE = "#257de0"     # LinearSVC / original model
ORANGE = "#f47230"   # Naive Bayes
AQUA = "#00b894"     # adversarially trained model
GRAY = "#9a9a9a"
TEXT = "#191919"
TEXT_2 = "#666666"

FIG_WIDTH = 6.0  # inches, full text width of an A4 page

ATTACK_LABELS = {
    "homoglyphs": "Homoglify",
    "hyphen": "Myślnik w domenie",
    "benign_words": "Legalne słowa",
    "subdomain_cloak": "Subdomena-zasłona",
    "percent_encoding": "Kodowanie %",
    "control_random_padding": "Kontrola (losowe)",
    "benign_words_alt": "Inne legalne słowa",
}

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Calibri", "Carlito", "Liberation Sans", "DejaVu Sans"],
    "font.size": 10,
    "axes.titlesize": 10,
    "axes.labelsize": 10,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "legend.fontsize": 9,
    "axes.edgecolor": TEXT_2,
    "axes.labelcolor": TEXT,
    "xtick.color": TEXT_2,
    "ytick.color": TEXT_2,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.color": "#e6e6e6",
    "grid.linewidth": 0.6,
    "legend.frameon": False,
    "axes.axisbelow": True,
    "savefig.dpi": 300,
})


def load_json(name):
    with open(RESULTS / name, encoding="utf-8") as file:
        return json.load(file)


def save(fig, name):
    fig.tight_layout(pad=0.4)
    fig.savefig(FIGURES / name)
    plt.close(fig)


def vocabulary_figure():
    baseline = load_json("baseline_metrics.json")["models"]
    extended = load_json("extended_metrics.json")

    sizes = [1000, 10000, 30000]
    nb = [baseline["nb_combined"]["f1"], extended["nb_10000"]["f1"],
          extended["nb_30000"]["f1"]]
    svm = [baseline["svm_combined"]["f1"], extended["svm_10000"]["f1"],
           extended["svm_30000"]["f1"]]

    fig, ax = plt.subplots(figsize=(FIG_WIDTH, 2.8))
    ax.plot(sizes, svm, "-o", color=BLUE, lw=2, ms=5, label="LinearSVC")
    ax.plot(sizes, nb, "-o", color=ORANGE, lw=2, ms=5, label="Naive Bayes")
    ax.axhline(0.92, color=GRAY, ls="--", lw=1)
    ax.text(30000, 0.925, "cel F1 = 0,92", ha="right", va="bottom",
            color=TEXT_2, fontsize=9)

    ax.set_xscale("log")
    ax.set_xticks(sizes)
    ax.set_xticklabels(["1 000", "10 000", "30 000"])
    ax.set_xlabel("Liczba cech TF-IDF")
    ax.set_ylabel("F1 (walidacja)")
    ax.set_ylim(0.6, 1.0)
    ax.legend(loc="lower right")
    save(fig, "fig_vocabulary.png")


def roc_pr_figure():
    test = pd.read_csv(ROOT / "data/processed/test.csv")
    pipeline = joblib.load(RESULTS / "models" / "svm_30000.joblib")
    scores = pipeline.decision_function(test["URL"].to_numpy())
    y = test["Label"].to_numpy()

    fpr, tpr, _ = roc_curve(y, scores)
    precision, recall, _ = precision_recall_curve(y, scores)
    metrics = load_json("test_metrics.json")

    fig, (left, right) = plt.subplots(1, 2, figsize=(FIG_WIDTH, 2.6))

    left.plot(fpr, tpr, color=BLUE, lw=2)
    left.plot([0, 1], [0, 1], color=GRAY, ls="--", lw=1)
    left.plot(metrics["fpr"], metrics["recall"], "o", color=TEXT, ms=4)
    left.set_xlabel("FPR")
    left.set_ylabel("TPR (recall)")
    left.set_title(f"ROC, AUC = {auc(fpr, tpr):.3f}".replace(".", ","))

    right.plot(recall, precision, color=BLUE, lw=2)
    right.plot(metrics["recall"], metrics["precision"], "o", color=TEXT, ms=4)
    right.set_xlabel("Recall")
    right.set_ylabel("Precision")
    right.set_title(
        f"PR, AP = {metrics['average_precision']:.3f}".replace(".", ",")
    )

    for ax in (left, right):
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1.02)

    save(fig, "fig_roc_pr.png")


def bar_labels(ax, bars):
    for bar in bars:
        value = bar.get_width()
        ax.text(value + 0.8, bar.get_y() + bar.get_height() / 2,
                f"{value:.1f}".replace(".", ","), va="center",
                fontsize=7.5, color=TEXT)


def attacks_figure():
    results = load_json("attack_results.json")
    order = ["homoglyphs", "hyphen", "benign_words", "subdomain_cloak",
             "percent_encoding", "control_random_padding"]

    svm = [results["svm_30000"]["attacks"][a]["evasion_rate"] * 100 for a in order]
    nb = [results["nb_30000"]["attacks"][a]["evasion_rate"] * 100 for a in order]

    y = np.arange(len(order))
    height = 0.38

    fig, ax = plt.subplots(figsize=(FIG_WIDTH, 3.2))
    b1 = ax.barh(y - height / 2 - 0.01, svm, height, color=BLUE, label="LinearSVC")
    b2 = ax.barh(y + height / 2 + 0.01, nb, height, color=ORANGE, label="Naive Bayes")
    bar_labels(ax, b1)
    bar_labels(ax, b2)

    ax.set_yticks(y)
    ax.set_yticklabels([ATTACK_LABELS[a] for a in order])
    ax.invert_yaxis()
    ax.set_xlim(0, 85)
    ax.set_xlabel("Odsetek URL-i, które ominęły filtr [%]")
    ax.grid(axis="y", visible=False)
    ax.legend(loc="lower right")
    save(fig, "fig_attacks.png")


def adversarial_figure():
    original = load_json("attack_results.json")["svm_30000"]["attacks"]
    adversarial = load_json("adversarial_results.json")["attacks"]["attacks"]

    order = ["homoglyphs", "hyphen", "benign_words", "subdomain_cloak",
             "percent_encoding", "benign_words_alt"]

    before = [
        original[name]["evasion_rate"] * 100
        if name in original
        else load_json("adversarial_results.json")
        ["original_model_benign_words_alt"]["evasion_rate"] * 100
        for name in order
    ]
    after = [adversarial[a]["evasion_rate"] * 100 for a in order]

    y = np.arange(len(order))
    height = 0.38

    fig, ax = plt.subplots(figsize=(FIG_WIDTH, 3.2))
    b1 = ax.barh(y - height / 2 - 0.01, before, height, color=BLUE,
                 label="Model oryginalny")
    b2 = ax.barh(y + height / 2 + 0.01, after, height, color=AQUA,
                 label="Po treningu z atakami")
    bar_labels(ax, b1)
    bar_labels(ax, b2)

    ax.set_yticks(y)
    ax.set_yticklabels([ATTACK_LABELS[a] for a in order])
    ax.invert_yaxis()
    ax.set_xlim(0, 85)
    ax.set_xlabel("Odsetek URL-i, które ominęły filtr [%]")
    ax.grid(axis="y", visible=False)
    ax.legend(loc="upper right")
    save(fig, "fig_adversarial.png")


def pipeline_figure():
    from matplotlib.patches import FancyBboxPatch

    steps = [
        ("Zbiór URL\n(Kaggle)", "#f2f2f2"),
        ("Czyszczenie\ndanych", "#f2f2f2"),
        ("Podział po\ndomenach", "#f2f2f2"),
        ("Cechy\nTF-IDF +\nstrukturalne", "#dbe9fb"),
        ("Klasyfikator\nNB / SVM", "#dbe9fb"),
        ("Próg\nFPR < 2%", "#dbe9fb"),
        ("Test\ni ataki", "#fde3d4"),
    ]

    fig, ax = plt.subplots(figsize=(FIG_WIDTH, 1.25))
    ax.set_xlim(0, len(steps))
    ax.set_ylim(0, 1)
    ax.axis("off")

    box_w, box_h = 0.84, 0.8
    for i, (label, color) in enumerate(steps):
        x = i + (1 - box_w) / 2
        ax.add_patch(FancyBboxPatch(
            (x, 0.1), box_w, box_h, boxstyle="round,pad=0.02,rounding_size=0.08",
            facecolor=color, edgecolor=TEXT_2, linewidth=0.8,
        ))
        ax.text(i + 0.5, 0.5, label, ha="center", va="center", fontsize=7.5, color=TEXT)
        if i < len(steps) - 1:
            ax.annotate("", xy=(i + 1 + (1 - box_w) / 2, 0.5),
                        xytext=(x + box_w, 0.5),
                        arrowprops=dict(arrowstyle="-|>", color=TEXT_2, lw=1))

    fig.savefig(FIGURES / "fig_pipeline.png", bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)


def main():
    FIGURES.mkdir(parents=True, exist_ok=True)
    pipeline_figure()
    vocabulary_figure()
    roc_pr_figure()
    attacks_figure()
    adversarial_figure()
    print("Report figures saved to", FIGURES)


if __name__ == "__main__":
    main()
