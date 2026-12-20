from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]

RESULTS = ROOT / "results/metrics/robustness"

FIGURES = ROOT / "results/figures/robustness"

FIGURES.mkdir(
    parents=True,
    exist_ok=True
)


def main():

    robustness = pd.read_csv(
        RESULTS / "robustness_comparison.csv"
    )

    external = pd.read_csv(
        RESULTS / "external_comparison.csv"
    )

    generators = pd.read_csv(
        RESULTS / "external_generator_results.csv"
    )

    names = {
        "original": "Original",
        "png_reference": "PNG reference",
        "jpeg_95": "JPEG Q95",
        "jpeg_50": "JPEG Q50",
        "resize_50": "Resize 50%",
        "gaussian_blur": "Gaussian blur",
        "gaussian_noise": "Gaussian noise",
    }

    robustness["display"] = robustness[
        "condition"
    ].map(names)

    fig, axes = plt.subplots(
        2,
        2,
        figsize=(17, 12)
    )

    fig.suptitle(
        "VeriVision AI — Robustness and Generalization",
        fontsize=19,
        fontweight="bold"
    )

    x = np.arange(len(robustness))

    # Plot 1: Robustness metrics

    axes[0, 0].bar(
        x - 0.2,
        robustness["accuracy"] * 100,
        width=0.4,
        label="Accuracy",
        color="#2563EB"
    )

    axes[0, 0].bar(
        x + 0.2,
        robustness["roc_auc"] * 100,
        width=0.4,
        label="ROC-AUC",
        color="#14B8A6"
    )

    axes[0, 0].set_xticks(
        x,
        robustness["display"],
        rotation=30,
        ha="right"
    )

    axes[0, 0].set_ylim(0, 105)
    axes[0, 0].set_ylabel("Percentage")
    axes[0, 0].set_title("Robustness Performance")
    axes[0, 0].legend()

    # Plot 2: Recall and false positives

    axes[0, 1].plot(
        robustness["display"],
        robustness["recall"] * 100,
        marker="o",
        linewidth=2,
        label="Synthetic recall",
        color="#DC2626"
    )

    axes[0, 1].plot(
        robustness["display"],
        robustness["false_positive_rate"] * 100,
        marker="s",
        linewidth=2,
        label="False positive rate",
        color="#7C3AED"
    )

    axes[0, 1].tick_params(
        axis="x",
        rotation=30
    )

    axes[0, 1].set_ylim(0, 105)
    axes[0, 1].set_ylabel("Percentage")
    axes[0, 1].set_title("Detection Stability")
    axes[0, 1].legend()

    # Plot 3: Cross-dataset performance

    external = external.set_index("condition")

    external[
        [
            "accuracy",
            "recall",
            "f1_score",
            "roc_auc"
        ]
    ].mul(100).plot(
        kind="bar",
        ax=axes[1, 0],
        color=[
            "#2563EB",
            "#DC2626",
            "#F59E0B",
            "#14B8A6"
        ],
        rot=0
    )

    axes[1, 0].set_ylim(0, 105)
    axes[1, 0].set_ylabel("Percentage")

    axes[1, 0].set_title(
        "External GenImage Performance"
    )

    # Plot 4: Generator-level detection rates

    pivot = generators.pivot(
        index="generator",
        columns="condition",
        values="detection_rate"
    ) * 100

    pivot.plot(
        kind="barh",
        ax=axes[1, 1],
        color=["#94A3B8", "#2563EB"]
    )

    axes[1, 1].set_xlim(0, 105)

    axes[1, 1].set_xlabel(
        "Detection rate (%)"
    )

    axes[1, 1].set_title(
        "External Generator Detection"
    )

    for ax in axes.flatten():

        ax.grid(
            alpha=0.15
        )

        ax.set_axisbelow(True)

    plt.tight_layout(
        rect=[0, 0, 1, 0.96]
    )

    destination = (
        FIGURES /
        "robustness_dashboard.png"
    )

    plt.savefig(
        destination,
        dpi=200,
        bbox_inches="tight"
    )

    plt.close()

    print("=" * 60)
    print("ROBUSTNESS VISUALIZATION SUCCESSFUL")
    print(destination)
    print("=" * 60)


if __name__ == "__main__":
    main()