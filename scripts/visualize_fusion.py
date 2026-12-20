import json
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parents[1]

with open(
    ROOT / "results/metrics/fusion_summary.json",
    encoding="utf-8"
) as file:

    summary = json.load(file)

pipeline = joblib.load(
    ROOT / "artifacts/fusion/fusion_pipeline.joblib"
)

ratios = (
    pipeline.pca.explained_variance_ratio_
)

cumulative = np.cumsum(ratios) * 100

components = np.arange(
    1,
    len(ratios) + 1
)

reduced_dim = summary["reduced_dim"]

target = summary["target_variance"] * 100

fig, axes = plt.subplots(
    1,
    2,
    figsize=(13, 5)
)

# Graph 1: Cumulative explained variance.

axes[0].plot(
    components,
    cumulative,
    color="#2563EB",
    linewidth=2
)

axes[0].axhline(
    target,
    color="#DC2626",
    linestyle="--",
    label=f"{target:.0f}% threshold"
)

axes[0].axvline(
    reduced_dim,
    color="#16A34A",
    linestyle="--",
    label=f"{reduced_dim} components"
)

axes[0].scatter(
    [reduced_dim],
    [cumulative[-1]],
    color="#16A34A",
    zorder=3
)

axes[0].set_title(
    "Cumulative Explained Variance"
)

axes[0].set_xlabel(
    "Number of Principal Components"
)

axes[0].set_ylabel(
    "Explained Variance (%)"
)

axes[0].set_ylim(0, 101)

axes[0].grid(alpha=0.2)

axes[0].legend()

# Graph 2: Dimensionality comparison.

bars = axes[1].bar(
    ["Before PCA", "After PCA"],
    [summary["combined_dim"], reduced_dim],
    color=["#64748B", "#2563EB"],
    width=0.6
)

axes[1].bar_label(
    bars,
    padding=4
)

axes[1].set_title(
    "Feature Dimensionality Reduction"
)

axes[1].set_ylabel(
    "Number of Features"
)

axes[1].set_ylim(
    0,
    summary["combined_dim"] * 1.2
)

fig.suptitle(
    "VeriVision AI - Feature Fusion and PCA",
    fontsize=15,
    fontweight="bold"
)

plt.tight_layout()

output = (
    ROOT
    / "results/figures/pca_explained_variance.png"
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
print("FUSION VISUALIZATION SUCCESSFUL")
print("=" * 60)

print(
    "Original dimensions:",
    summary["combined_dim"]
)

print(
    "Reduced dimensions:",
    reduced_dim
)

print(
    "Retained variance:",
    f"{cumulative[-1]:.4f}%"
)

print("Output:", output)