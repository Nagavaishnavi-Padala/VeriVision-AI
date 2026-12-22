
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from sklearn.metrics import confusion_matrix


ROOT = Path(__file__).resolve().parents[1]

PREDICTIONS = (
    ROOT / "artifacts" / "diagnostic"
    / "diagnostic_predictions.csv"
)

CATEGORY_RESULTS = (
    ROOT / "results" / "metrics" / "diagnostic"
    / "category_performance.csv"
)

OUTPUT_DIR = (
    ROOT / "results" / "figures" / "diagnostic"
)


def main():

    print("=" * 65)
    print("VERIVISION AI - DIAGNOSTIC VISUALIZATION")
    print("=" * 65)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(PREDICTIONS)
    categories = pd.read_csv(CATEGORY_RESULTS)

    threshold = float(df["threshold"].iloc[0])

    actual = df["actual_label"].astype(int)
    predicted = df["predicted_label"].astype(int)

    real = df.loc[
        actual == 0, "anomaly_score"
    ]

    synthetic = df.loc[
        actual == 1, "anomaly_score"
    ]

    fig, axes = plt.subplots(
        2, 2, figsize=(16, 11)
    )

    fig.suptitle(
        "VeriVision AI - Real-World Diagnostic Evaluation",
        fontsize=19,
        fontweight="bold"
    )

    # 1. Category-wise accuracy

    ax = axes[0, 0]

    names = categories["category"].str.replace(
        "/", "\n", regex=False
    )

    accuracy = categories["accuracy"] * 100

    colors = [
        "#16a34a" if c.startswith("authentic")
        else "#2563eb"
        for c in categories["category"]
    ]

    bars = ax.bar(
        names,
        accuracy,
        color=colors,
        alpha=0.85
    )

    ax.bar_label(
        bars,
        fmt="%.1f%%",
        padding=4
    )

    ax.set_ylim(0, 110)
    ax.set_ylabel("Accuracy (%)")
    ax.set_title("Category-wise Detection Accuracy")
    ax.grid(axis="y", alpha=0.2)

    # 2. Anomaly score distribution

    ax = axes[0, 1]

    boxes = ax.boxplot(
        [real, synthetic],
        tick_labels=[
            "Authentic",
            "AI-generated"
        ],
        patch_artist=True
    )

    boxes["boxes"][0].set_facecolor("#86efac")
    boxes["boxes"][1].set_facecolor("#93c5fd")

    ax.axhline(
        threshold,
        color="red",
        linestyle="--",
        label=f"Threshold: {threshold:.6f}"
    )

    ax.set_ylabel("Anomaly Score")
    ax.set_title("Anomaly Score Distribution")
    ax.legend()
    ax.grid(alpha=0.2)

    # 3. Confusion matrix

    ax = axes[1, 0]

    matrix = confusion_matrix(
        actual,
        predicted,
        labels=[0, 1]
    )

    ax.imshow(
        matrix,
        cmap="Blues"
    )

    for i in range(2):
        for j in range(2):

            ax.text(
                j,
                i,
                str(matrix[i, j]),
                ha="center",
                va="center",
                fontsize=22,
                fontweight="bold",
                color=(
                    "white"
                    if matrix[i, j] > matrix.max() / 2
                    else "black"
                )
            )

    ax.set_xticks(
        [0, 1],
        ["Authentic", "AI-generated"]
    )

    ax.set_yticks(
        [0, 1],
        ["Authentic", "AI-generated"]
    )

    ax.set_xlabel("Predicted Class")
    ax.set_ylabel("Actual Class")
    ax.set_title("Confusion Matrix")

    # 4. Individual image anomaly scores

    ax = axes[1, 1]

    indices = np.arange(1, len(df) + 1)

    real_mask = actual == 0
    ai_mask = actual == 1

    ax.scatter(
        indices[real_mask],
        df.loc[real_mask, "anomaly_score"],
        color="#16a34a",
        label="Authentic",
        s=65
    )

    ax.scatter(
        indices[ai_mask],
        df.loc[ai_mask, "anomaly_score"],
        color="#2563eb",
        label="AI-generated",
        s=65
    )

    incorrect = actual != predicted

    ax.scatter(
        indices[incorrect],
        df.loc[incorrect, "anomaly_score"],
        facecolors="none",
        edgecolors="red",
        linewidths=1.8,
        s=150,
        label="Misclassified"
    )

    ax.axhline(
        threshold,
        color="red",
        linestyle="--",
        label="Detection Threshold"
    )

    ax.set_xlabel("Image Index")
    ax.set_ylabel("Anomaly Score")
    ax.set_title("Individual Image Predictions")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.2)

    fig.tight_layout(
        rect=[0, 0, 1, 0.95]
    )

    output_path = (
        OUTPUT_DIR / "diagnostic_dashboard.png"
    )

    fig.savefig(
        output_path,
        dpi=180,
        bbox_inches="tight"
    )

    plt.close(fig)

    print("[PASS] Diagnostic dashboard generated")
    print(f"Images visualized: {len(df)}")
    print(f"Saved to: {output_path}")
    print("=" * 65)


if __name__ == "__main__":
    main()
