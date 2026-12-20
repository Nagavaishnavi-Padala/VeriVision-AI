from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

from sklearn.preprocessing import StandardScaler


ROOT = Path(__file__).resolve().parents[1]

CACHE = ROOT / "features_cache/forensic"

features = np.load(
    CACHE / "train_features.npy",
    allow_pickle=False
)

# Fit the visualization scaler on training data only.

scaler = StandardScaler()

scaled = scaler.fit_transform(features)

rng = np.random.default_rng(42)

indices = rng.choice(
    len(scaled),
    size=min(80, len(scaled)),
    replace=False
)

sample = scaled[indices]

fig, ax = plt.subplots(
    figsize=(15, 7)
)

heatmap = ax.imshow(
    sample,
    aspect="auto",
    cmap="coolwarm",
    vmin=-3,
    vmax=3,
    interpolation="nearest"
)

groups = [
    ("FFT", 8),
    ("DCT", 8),
    ("Noise", 6),
    ("Compression", 4),
    ("LBP", 10)
]

positions = []
labels = []
start = 0

for statistic in ["Mean", "Std"]:

    for group, size in groups:

        positions.append(
            start + (size - 1) / 2
        )

        labels.append(
            f"{group}\n{statistic}"
        )

        start += size

        if start < 72:

            ax.axvline(
                start - 0.5,
                color="black",
                linewidth=0.6
            )

ax.set_xticks(positions, labels)

ax.tick_params(
    axis="x",
    labelsize=9
)

ax.set_ylabel("Sample authentic training images")

ax.set_title(
    "VeriVision AI - Forensic Feature Heatmap",
    fontsize=15,
    fontweight="bold"
)

fig.colorbar(
    heatmap,
    ax=ax,
    label="Standardized feature value"
)

plt.tight_layout()

output = (
    ROOT / "results/figures/forensic_features.png"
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
print("FORENSIC VISUALIZATION SUCCESSFUL")
print("=" * 60)

print("Training images:", len(features))
print("Feature dimensions:", features.shape[1])
print("Output:", output)