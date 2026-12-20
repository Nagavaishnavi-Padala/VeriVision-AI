import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]

with open(
    ROOT / "results/metrics/anomaly_summary.json",
    encoding="utf-8"
) as file:

    summary = json.load(file)

scores = pd.read_csv(
    ROOT
    / "results/metrics/anomaly_calibration_scores.csv"
)

train = scores.loc[
    scores["split"] == "train",
    "anomaly_score"
].to_numpy()

validation = scores.loc[
    scores["split"] == "validation",
    "anomaly_score"
].to_numpy()

threshold = summary["threshold"]

all_scores = np.concatenate([
    train,
    validation
])

bins = np.linspace(
    all_scores.min(),
    all_scores.max(),
    40
)

fig, axes = plt.subplots(
    1,
    2,
    figsize=(14, 6)
)

# Graph 1: Anomaly score distributions.

axes[0].hist(
    train,
    bins=bins,
    density=True,
    alpha=0.55,
    color="#2563EB",
    label="Authentic training"
)

axes[0].hist(
    validation,
    bins=bins,
    density=True,
    alpha=0.55,
    color="#16A34A",
    label="Authentic validation"
)

axes[0].axvline(
    threshold,
    color="#DC2626",
    linestyle="--",
    linewidth=2,
    label=f"Threshold: {threshold:.5f}"
)

axes[0].set_title(
    "Anomaly Score Distribution"
)

axes[0].set_xlabel(
    "Anomaly Score"
)

axes[0].set_ylabel(
    "Density"
)

axes[0].legend()

# Graph 2: Validation calibration results.

flagged = int(
    np.sum(validation > threshold)
)

accepted = len(validation) - flagged

bars = axes[1].bar(
    ["Accepted", "Flagged as anomalous"],
    [accepted, flagged],
    color=["#16A34A", "#F59E0B"]
)

axes[1].bar_label(
    bars,
    padding=4
)

axes[1].set_title(
    "Authentic Validation Predictions"
)

axes[1].set_ylabel(
    "Number of Images"
)

axes[1].set_ylim(
    0,
    len(validation) * 1.1
)

axes[1].text(
    0.5,
    0.92,
    f"Observed false-positive rate: "
    f"{flagged / len(validation) * 100:.2f}%",
    transform=axes[1].transAxes,
    ha="center"
)

fig.suptitle(
    "VeriVision AI - Isolation Forest Calibration",
    fontsize=15,
    fontweight="bold"
)

plt.tight_layout()

output = (
    ROOT
    / "results/figures/anomaly_score_distribution.png"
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

print("=" * 60)
print("ANOMALY VISUALIZATION SUCCESSFUL")
print("=" * 60)

print("Training images:", len(train))

print("Validation images:", len(validation))

print("Threshold:", threshold)

print("Validation images accepted:", accepted)

print("Validation images flagged:", flagged)

print("Output:", output)