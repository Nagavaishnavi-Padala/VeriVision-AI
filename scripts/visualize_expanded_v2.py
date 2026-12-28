import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd

from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def main():

    df = pd.read_csv(
        ROOT /
        "data/optimization/splits/expanded_v2_manifest.csv"
    )

    output = (
        ROOT / "results/figures/dataset_expansion"
    )

    output.mkdir(parents=True, exist_ok=True)

    plt.style.use("seaborn-v0_8-whitegrid")

    fig, axes = plt.subplots(
        2, 2,
        figsize=(15, 11)
    )

    fig.suptitle(
        "VeriVision AI - Expanded Authentic Dataset",
        fontsize=22,
        fontweight="bold"
    )

    # Dataset growth

    before = 4000
    part1 = 11539
    after = len(df)

    bars = axes[0, 0].bar(
        ["Original", "Part 1", "Part 2"],
        [before, part1, after],
        color=["#94a3b8", "#3b82f6", "#16a34a"]
    )

    axes[0, 0].bar_label(bars, padding=4)
    axes[0, 0].set_title("Dataset Growth")
    axes[0, 0].set_ylabel("Images")
    axes[0, 0].set_ylim(0, after * 1.15)

    # Split distribution

    counts = df["split"].value_counts()

    bars = axes[0, 1].bar(
        counts.index,
        counts.values,
        color=["#2563eb", "#f59e0b"]
    )

    axes[0, 1].bar_label(bars, padding=4)
    axes[0, 1].set_title("Training and Validation")
    axes[0, 1].set_ylim(0, max(counts) * 1.15)

    # Dataset sources

    source_counts = df["source"].value_counts()

    axes[1, 0].pie(
        source_counts.values,
        labels=source_counts.index,
        autopct="%1.1f%%",
        colors=["#2563eb", "#14b8a6"],
        startangle=90
    )

    axes[1, 0].set_title("Dataset Source Distribution")

    # Augmentation distribution

    aug = (
        df["augmentation"]
        .value_counts()
        .sort_values()
    )

    labels = [
        value.replace("_", " ").title()
        for value in aug.index
    ]

    bars = axes[1, 1].barh(
        labels,
        aug.values,
        color="#6366f1"
    )

    axes[1, 1].bar_label(bars, padding=3)
    axes[1, 1].set_xlim(0, max(aug) * 1.18)
    axes[1, 1].set_title("Augmentation Distribution")

    fig.tight_layout(
        rect=[0, 0, 1, 0.94]
    )

    path = output / "dataset_expansion_part2.png"

    fig.savefig(
        path,
        dpi=200,
        bbox_inches="tight"
    )

    plt.close(fig)

    print("DATASET VISUALIZATION SUCCESSFUL")
    print(path)


if __name__ == "__main__":
    main()