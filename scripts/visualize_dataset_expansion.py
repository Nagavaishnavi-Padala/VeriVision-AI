
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]

METRICS = ROOT / "results/metrics/dataset_expansion"

OUTPUT = ROOT / "results/figures/dataset_expansion"


def main():

    OUTPUT.mkdir(
        parents=True,
        exist_ok=True
    )

    summary = json.loads(
        (
            METRICS
            / "dataset_expansion_summary.json"
        ).read_text(encoding="utf-8")
    )

    frame = pd.read_csv(
        METRICS / "augmentation_distribution.csv"
    )

    fig, axes = plt.subplots(
        2, 2,
        figsize=(16, 11)
    )

    fig.suptitle(
        "VeriVision AI - Authentic Dataset Expansion",
        fontsize=20,
        fontweight="bold"
    )

    ax = axes[0, 0]

    bars = ax.bar(
        ["Original", "Expanded"],
        [
            summary["total_originals"],
            summary["total_images"]
        ],
        color=["#2563eb", "#16a34a"]
    )

    ax.bar_label(bars, padding=4)

    ax.set_title("Dataset Growth")

    ax.set_ylabel("Images")

    ax.margins(y=0.15)

    ax = axes[0, 1]

    ax.pie(
        [
            summary["training_images"],
            summary["validation_images"]
        ],
        labels=["Training", "Validation"],
        autopct="%1.1f%%",
        colors=["#2563eb", "#f59e0b"]
    )

    ax.set_title("Dataset Split Distribution")

    ax = axes[1, 0]

    counts = (
        frame[
            frame["augmentation"] != "original"
        ]
        .groupby("augmentation")["images"]
        .sum()
        .sort_values()
    )

    bars = ax.barh(
        counts.index,
        counts.values,
        color="#0d9488"
    )

    ax.bar_label(bars, padding=3)

    ax.margins(x=0.15)

    ax.set_title("Augmentation Distribution")

    ax.set_xlabel("Images")

    ax = axes[1, 1]

    pivot = frame.pivot(
        index="augmentation",
        columns="split",
        values="images"
    ).fillna(0)

    pivot.plot(
        kind="bar",
        ax=ax
    )

    ax.set_title("Augmentation by Dataset Split")

    ax.set_xlabel("")

    ax.set_ylabel("Images")

    ax.tick_params(
        axis="x",
        rotation=30
    )

    fig.tight_layout(
        rect=[0, 0, 1, 0.95]
    )

    path = (
        OUTPUT
        / "dataset_expansion_dashboard.png"
    )

    fig.savefig(
        path,
        dpi=180,
        bbox_inches="tight"
    )

    plt.close(fig)

    print("[PASS] Dataset expansion dashboard")

    print(f"Saved to: {path}")


if __name__ == "__main__":
    main()
