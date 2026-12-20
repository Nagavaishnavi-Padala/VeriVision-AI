import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from sklearn.metrics import roc_curve


ROOT = Path(__file__).resolve().parents[1]

METRICS = ROOT / "results/metrics/evaluation"

OUTPUT = ROOT / "results/figures/evaluation"

OUTPUT.mkdir(
    parents=True,
    exist_ok=True
)

comparison = pd.read_csv(
    METRICS / "model_comparison.csv"
)

predictions = pd.read_csv(
    METRICS / "test_predictions.csv"
)

generators = pd.read_csv(
    METRICS / "generator_results.csv"
)

with open(
    METRICS / "controlled_jpeg_summary.json",
    encoding="utf-8"
) as file:

    jpeg = json.load(file)

fig, axes = plt.subplots(
    2,
    3,
    figsize=(19, 11)
)

# Graph 1: Model comparison.

columns = [
    "accuracy",
    "precision",
    "recall",
    "f1_score",
    "roc_auc"
]

labels = [
    "Accuracy",
    "Precision",
    "Recall",
    "F1",
    "ROC-AUC"
]

x = np.arange(len(columns))

width = 0.25

colors = [
    "#64748B",
    "#F59E0B",
    "#2563EB"
]

for i, row in comparison.iterrows():

    values = [
        row[column] * 100
        for column in columns
    ]

    axes[0, 0].bar(
        x + (i - 1) * width,
        values,
        width,
        label=row["model"],
        color=colors[i]
    )

axes[0, 0].set_xticks(x, labels)

axes[0, 0].set_ylim(0, 105)

axes[0, 0].set_ylabel("Percentage")

axes[0, 0].set_title(
    "Ablation Study"
)

axes[0, 0].legend(fontsize=8)

# Graph 2: ROC curves.

for i, row in comparison.iterrows():

    subset = predictions[
        predictions["model"] == row["model"]
    ]

    fpr, tpr, _ = roc_curve(
        subset["label"],
        subset["anomaly_score"]
    )

    axes[0, 1].plot(
        fpr,
        tpr,
        color=colors[i],
        label=(
            f"{row['model']} "
            f"({row['roc_auc']:.3f})"
        )
    )

axes[0, 1].plot(
    [0, 1],
    [0, 1],
    linestyle="--",
    color="gray"
)

axes[0, 1].set_title("ROC Curves")

axes[0, 1].set_xlabel(
    "False Positive Rate"
)

axes[0, 1].set_ylabel(
    "True Positive Rate"
)

axes[0, 1].legend(fontsize=8)

# Graph 3: Proposed confusion matrix.

proposed = comparison[
    comparison["model"] == "Proposed fusion"
].iloc[0]

matrix = np.array([
    [
        proposed["true_negatives"],
        proposed["false_positives"]
    ],
    [
        proposed["false_negatives"],
        proposed["true_positives"]
    ]
], dtype=int)

axes[0, 2].imshow(
    matrix,
    cmap="Blues"
)

for i in range(2):

    for j in range(2):

        axes[0, 2].text(
            j,
            i,
            str(matrix[i, j]),
            ha="center",
            va="center",
            fontsize=18,
            color=(
                "white"
                if matrix[i, j] > matrix.max() / 2
                else "black"
            )
        )

axes[0, 2].set_xticks(
    [0, 1],
    ["Authentic", "AI-generated"]
)

axes[0, 2].set_yticks(
    [0, 1],
    ["Authentic", "AI-generated"]
)

axes[0, 2].set_xlabel("Predicted Label")

axes[0, 2].set_ylabel("True Label")

axes[0, 2].set_title(
    "Proposed Model Confusion Matrix"
)

# Graph 4: Generator-wise detection.

subset = generators[
    generators["model"] == "Proposed fusion"
].sort_values("detection_rate")

bars = axes[1, 0].barh(
    subset["generator"],
    subset["detection_rate"] * 100,
    color="#2563EB"
)

axes[1, 0].bar_label(
    bars,
    fmt="%.1f%%",
    padding=3,
    fontsize=8
)

axes[1, 0].set_xlim(0, 115)

axes[1, 0].set_title(
    "Generator-wise Detection Rate"
)

axes[1, 0].set_xlabel("Recall (%)")

# Graph 5: Original anomaly score distributions.

subset = predictions[
    predictions["model"] == "Proposed fusion"
]

authentic = subset.loc[
    subset["label"] == 0,
    "anomaly_score"
]

synthetic = subset.loc[
    subset["label"] == 1,
    "anomaly_score"
]

bins = np.linspace(
    subset["anomaly_score"].min(),
    subset["anomaly_score"].max(),
    40
)

axes[1, 1].hist(
    authentic,
    bins=bins,
    alpha=0.55,
    label="Authentic",
    color="#2563EB"
)

axes[1, 1].hist(
    synthetic,
    bins=bins,
    alpha=0.55,
    label="AI-generated",
    color="#F59E0B"
)

axes[1, 1].axvline(
    proposed["threshold"],
    color="#DC2626",
    linestyle="--",
    label="Threshold"
)

axes[1, 1].set_title(
    "Test Anomaly Score Distribution"
)

axes[1, 1].set_xlabel(
    "Anomaly Score"
)

axes[1, 1].legend(fontsize=8)

# Graph 6: Format-controlled comparison.

selected = [
    "accuracy",
    "recall",
    "f1_score",
    "roc_auc"
]

x = np.arange(len(selected))

axes[1, 2].bar(
    x - 0.18,
    [proposed[k] * 100 for k in selected],
    0.36,
    color="#2563EB",
    label="Original"
)

axes[1, 2].bar(
    x + 0.18,
    [jpeg[k] * 100 for k in selected],
    0.36,
    color="#16A34A",
    label="JPEG controlled"
)

axes[1, 2].set_xticks(
    x,
    ["Accuracy", "Recall", "F1", "ROC-AUC"]
)

axes[1, 2].set_ylim(0, 105)

axes[1, 2].set_title(
    "Controlled JPEG Evaluation"
)

axes[1, 2].set_ylabel("Percentage")

axes[1, 2].legend()

fig.suptitle(
    "VeriVision AI - Experimental Evaluation",
    fontsize=19,
    fontweight="bold"
)

plt.tight_layout()

path = OUTPUT / "evaluation_dashboard.png"

plt.savefig(
    path,
    dpi=300,
    bbox_inches="tight"
)

plt.close()

print("=" * 60)
print("EVALUATION VISUALIZATION SUCCESSFUL")
print("=" * 60)

print("Output:", path)