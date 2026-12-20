import json

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parents[1]

METRICS = (
    ROOT /
    "results/metrics/explainability"
)

FIGURES = (
    ROOT /
    "results/figures/explainability"
)

FIGURES.mkdir(
    parents=True,
    exist_ok=True
)


def main():

    authentic = json.loads(
        (
            METRICS /
            "authentic_explanation.json"
        ).read_text(
            encoding="utf-8"
        )
    )

    synthetic = json.loads(
        (
            METRICS /
            "synthetic_explanation.json"
        ).read_text(
            encoding="utf-8"
        )
    )

    reports = [
        authentic,
        synthetic
    ]

    names = [
        "Authentic sample",
        "Synthetic sample"
    ]

    colors = [
        "#2563EB",
        "#DC2626"
    ]

    fig, axes = plt.subplots(
        2,
        2,
        figsize=(14, 10)
    )

    fig.suptitle(
        "VeriVision AI - Comparative Explanation",
        fontsize=19,
        fontweight="bold"
    )

    x = np.arange(2)

    # Plot 1: Anomaly score comparison

    axes[0, 0].bar(
        x,
        [
            report["anomaly_score"]
            for report in reports
        ],
        color=colors
    )

    axes[0, 0].axhline(
        authentic["threshold"],
        color="black",
        linestyle="--",
        label="Detection threshold"
    )

    axes[0, 0].set_xticks(
        x,
        names
    )

    axes[0, 0].set_ylabel(
        "Anomaly score"
    )

    axes[0, 0].set_title(
        "Anomaly Score Comparison"
    )

    axes[0, 0].legend()

    # Plot 2: Noise residual energy

    axes[0, 1].bar(
        names,
        [
            report["noise_residual_rms"]
            for report in reports
        ],
        color=colors
    )

    axes[0, 1].set_ylabel(
        "Residual RMS"
    )

    axes[0, 1].set_title(
        "Noise Residual Energy"
    )

    # Plot 3: Occlusion sensitivity

    region_indices = np.arange(1, 10)

    for report, name, color in zip(
        reports,
        names,
        colors
    ):

        axes[1, 0].plot(
            region_indices,
            [
                region["score_change"]
                for region in report["regions"]
            ],
            marker="o",
            color=color,
            label=name
        )

    axes[1, 0].axhline(
        0,
        color="black",
        linewidth=1
    )

    axes[1, 0].set_xticks(
        region_indices
    )

    axes[1, 0].set_xlabel(
        "Masked region"
    )

    axes[1, 0].set_ylabel(
        "Reference - masked score"
    )

    axes[1, 0].set_title(
        "Region Sensitivity Comparison"
    )

    axes[1, 0].legend()

    # Plot 4: Semantic and forensic sensitivity

    for index, report in enumerate(reports):

        analysis = report[
            "feature_analysis"
        ]

        if analysis is None:

            raise RuntimeError(
                "Feature analysis missing for "
                f"{names[index]}"
            )

        axes[1, 1].bar(
            x + (index - 0.5) * 0.35,
            [
                analysis[
                    "semantic_score_change"
                ],
                analysis[
                    "forensic_score_change"
                ],
            ],
            width=0.35,
            color=colors[index],
            label=names[index]
        )

    axes[1, 1].set_xticks(
        x,
        [
            "Semantic",
            "Forensic"
        ]
    )

    axes[1, 1].axhline(
        0,
        color="black",
        linewidth=1
    )

    axes[1, 1].set_ylabel(
        "Full score - replacement score"
    )

    axes[1, 1].set_title(
        "Feature Group Sensitivity"
    )

    axes[1, 1].legend()

    for ax in axes.flatten():

        ax.grid(alpha=0.15)

        ax.set_axisbelow(True)

    fig.text(
        0.5,
        0.015,
        (
            "Illustrative analysis of two fixed samples; "
            "not a population-level performance comparison."
        ),
        ha="center",
        fontsize=10
    )

    plt.tight_layout(
        rect=[0, 0.04, 1, 0.95]
    )

    destination = (
        FIGURES /
        "explanation_comparison.png"
    )

    plt.savefig(
        destination,
        dpi=200,
        bbox_inches="tight"
    )

    plt.close(fig)

    print("=" * 60)
    print("EXPLANATION VISUALIZATION SUCCESSFUL")
    print(destination)
    print("=" * 60)


if __name__ == "__main__":
    main()