import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parents[1]

with open(
    ROOT / "results/metrics/preprocessing_summary.json",
    encoding="utf-8"
) as file:

    summary = json.load(file)


splits = [
    "train",
    "validation",
    "test"
]

labels = [
    "Training",
    "Validation",
    "Testing"
]

before = [
    summary["splits"][split]["before"]
    for split in splits
]

after = [
    summary["splits"][split]["after"]
    for split in splits
]

x = np.arange(len(labels))

width = 0.35

fig, axes = plt.subplots(
    1,
    2,
    figsize=(13, 5)
)

# Before vs after preprocessing.

bars1 = axes[0].bar(
    x - width / 2,
    before,
    width,
    color="#64748B",
    label="Before"
)

bars2 = axes[0].bar(
    x + width / 2,
    after,
    width,
    color="#2563EB",
    label="After"
)

axes[0].bar_label(
    bars1,
    padding=3
)

axes[0].bar_label(
    bars2,
    padding=3
)

axes[0].set_xticks(
    x,
    labels
)

axes[0].set_title(
    "Dataset Before and After Cleaning"
)

axes[0].set_ylabel(
    "Number of Images"
)

axes[0].set_ylim(
    0,
    max(before) * 1.15
)

axes[0].legend()

# Image retention.

accepted = summary["accepted_images"]

rejected = summary["rejected_images"]

values = [accepted, rejected]

axes[1].pie(
    values,
    labels=["Accepted", "Rejected"],
    colors=["#16A34A", "#DC2626"],
    autopct="%1.2f%%",
    startangle=90
)

axes[1].set_title(
    "Image Retention"
)

fig.suptitle(
    "VeriVision AI - Preprocessing Summary",
    fontsize=15,
    fontweight="bold"
)

plt.tight_layout()

output = (
    ROOT
    / "results/figures/preprocessing_summary.png"
)

output.parent.mkdir(
    parents=True,
    exist_ok=True
)

plt.savefig(
    output,
    dpi=300,
    bbox_inches="tight"
)

plt.close()

print("PREPROCESSING VISUALIZATION SUCCESSFUL")

print(output)