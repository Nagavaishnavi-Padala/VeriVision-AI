
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]

METRICS = ROOT / "results/metrics/feature_analysis"

OUTPUT = ROOT / "results/figures/feature_analysis"


def main():

    OUTPUT.mkdir(
        parents=True,
        exist_ok=True
    )

    models = pd.read_csv(
        METRICS / "model_comparison.csv"
    )

    categories = pd.read_csv(
        METRICS / "category_comparison.csv"
    )

    contributions = pd.read_csv(
        METRICS / "feature_group_contribution.csv"
    )

    transforms = pd.read_csv(
        METRICS / "transformation_comparison.csv"
    )

    fig, axes = plt.subplots(
        2, 3,
        figsize=(20, 12)
    )

    fig.suptitle(
        "VeriVision AI - Feature-Level Investigation",
        fontsize=21,
        fontweight="bold"
    )

    # 1. Model performance.

    ax = axes[0, 0]

    x = np.arange(len(models))

    width = 0.25

    for index, metric in enumerate([
        "accuracy",
        "balanced_accuracy",
        "roc_auc"
    ]):

        ax.bar(
            x + (index - 1) * width,
            models[metric] * 100,
            width,
            label=metric.replace("_", " ").title()
        )

    ax.set_xticks(
        x,
        models["model"],
        rotation=15
    )

    ax.set_ylim(0, 110)
    ax.set_ylabel("Percentage")
    ax.set_title("Detector Performance")
    ax.legend(fontsize=8)
    ax.grid(axis="y", alpha=0.2)

    # 2. False positive rate.

    ax = axes[0, 1]

    bars = ax.bar(
        models["model"],
        models["false_positive_rate"] * 100,
        color="#dc2626",
        alpha=0.8
    )

    ax.bar_label(
        bars,
        fmt="%.1f%%",
        padding=4
    )

    ax.set_ylim(0, 110)
    ax.set_ylabel("False Positive Rate (%)")
    ax.set_title("Authentic Image Misclassification")
    ax.tick_params(axis="x", rotation=15)

    # 3. Category comparison.

    ax = axes[0, 2]

    pivot = categories.pivot(
        index="category",
        columns="model",
        values="accuracy"
    ) * 100

    pivot.plot(
        kind="bar",
        ax=ax
    )

    ax.set_ylim(0, 110)
    ax.set_ylabel("Accuracy (%)")
    ax.set_xlabel("")
    ax.set_title("Category-wise Accuracy")
    ax.tick_params(axis="x", rotation=25)
    ax.legend(fontsize=8)

    # 4. Feature group mean replacement.

    ax = axes[1, 0]

    x = np.arange(len(contributions))

    ax.bar(
        x - 0.18,
        contributions[
            "semantic_replacement_change"
        ],
        0.36,
        label="Semantic replacement"
    )

    ax.bar(
        x + 0.18,
        contributions[
            "forensic_replacement_change"
        ],
        0.36,
        label="Forensic replacement"
    )

    ax.axhline(
        0,
        color="black",
        linewidth=0.8
    )

    ax.set_xticks(
        x,
        contributions["category"],
        rotation=25
    )

    ax.set_ylabel("Original - Replaced Score")
    ax.set_title("Feature Group Sensitivity")
    ax.legend(fontsize=8)

    # 5. Transformation false positives.

    ax = axes[1, 1]

    ax.bar(
        transforms["condition"],
        transforms["false_positive_rate"] * 100,
        color="#ea580c"
    )

    ax.set_ylim(0, 110)
    ax.set_ylabel("False Positive Rate (%)")
    ax.set_title("Transformation Sensitivity")
    ax.tick_params(axis="x", rotation=35)

    # 6. Paired anomaly score changes.

    ax = axes[1, 2]

    changes = transforms["mean_score_change"]

    colors = [
        "#dc2626" if value > 0
        else "#16a34a"
        for value in changes
    ]

    ax.bar(
        transforms["condition"],
        changes,
        color=colors
    )

    ax.axhline(
        0,
        color="black",
        linewidth=0.8
    )

    ax.set_ylabel("Mean Anomaly Score Change")
    ax.set_title("Effect of Image Transformations")
    ax.tick_params(axis="x", rotation=35)

    fig.tight_layout(
        rect=[0, 0, 1, 0.95]
    )

    path = OUTPUT / "feature_analysis_dashboard.png"

    fig.savefig(
        path,
        dpi=180,
        bbox_inches="tight"
    )

    plt.close(fig)

    print("[PASS] Feature analysis dashboard generated")

    print(f"Saved to: {path}")


if __name__ == "__main__":
    main()
