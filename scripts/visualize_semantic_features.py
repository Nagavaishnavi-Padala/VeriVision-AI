from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

from sklearn.decomposition import PCA


ROOT = Path(__file__).resolve().parents[1]

CACHE = ROOT / "features_cache/semantic"

features = np.load(
    CACHE / "train_features.npy",
    allow_pickle=False
)

pca = PCA(
    n_components=2,
    random_state=42
)

projected = pca.fit_transform(
    features
)

fig, ax = plt.subplots(
    figsize=(9, 6)
)

ax.scatter(
    projected[:, 0],
    projected[:, 1],
    color="#2563EB",
    alpha=0.45,
    s=12
)

variance = (
    pca.explained_variance_ratio_ * 100
)

ax.set_xlabel(
    f"Principal Component 1 ({variance[0]:.2f}%)"
)

ax.set_ylabel(
    f"Principal Component 2 ({variance[1]:.2f}%)"
)

ax.set_title(
    "VeriVision AI - Authentic Semantic Features",
    fontsize=14,
    fontweight="bold"
)

ax.grid(
    alpha=0.2
)

plt.tight_layout()

output = (
    ROOT / "results/figures/semantic_features.png"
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
print("SEMANTIC VISUALIZATION SUCCESSFUL")
print("=" * 60)

print("Training images:", len(features))

print(
    "Explained variance:",
    variance.tolist()
)

print("Output:", output)
