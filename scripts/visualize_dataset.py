import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]

MANIFEST = ROOT / "data/splits/dataset_manifest.csv"
OUTPUT = ROOT / "results/figures"

OUTPUT.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(MANIFEST)

df["class"] = df["label"].map({
    0: "Authentic",
    1: "AI-generated"
})

# Graph 1: Dataset split distribution

distribution = pd.crosstab(
    df["split"],
    df["class"]
)

distribution = distribution.reindex(
    ["train", "validation", "test"],
    fill_value=0
)

distribution = distribution.reindex(
    columns=["Authentic", "AI-generated"],
    fill_value=0
)

distribution.index = [
    "Training",
    "Validation",
    "Testing"
]

ax = distribution.plot(
    kind="bar",
    figsize=(9, 6),
    color=["#2563EB", "#F59E0B"],
    width=0.65
)

for container in ax.containers:
    ax.bar_label(container, padding=3)

plt.title(
    "VeriVision AI - Dataset Split Distribution",
    fontsize=14,
    fontweight="bold"
)

plt.xlabel("Dataset Split")
plt.ylabel("Number of Images")
plt.xticks(rotation=0)
plt.legend()
plt.ylim(0, 4000)
plt.tight_layout()

plt.savefig(
    OUTPUT / "dataset_distribution.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()

# Graph 2: Generator distribution

synthetic = df[df["label"] == 1]

generators = (
    synthetic["generator"]
    .value_counts()
    .sort_index()
)

fig, ax = plt.subplots(figsize=(11, 6))

bars = ax.barh(
    generators.index,
    generators.values,
    color="#2563EB"
)

ax.bar_label(bars, padding=4)

ax.set_title(
    "VeriVision AI - Synthetic Generator Distribution",
    fontsize=14,
    fontweight="bold"
)

ax.set_xlabel("Number of Images")
ax.set_ylabel("Generative Model")
ax.set_xlim(0, 130)
ax.invert_yaxis()

plt.tight_layout()

plt.savefig(
    OUTPUT / "generator_distribution.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()

print("=" * 60)
print("DATASET VISUALIZATION SUCCESSFUL")
print("=" * 60)

print("Generated files:")
print(OUTPUT / "dataset_distribution.png")
print(OUTPUT / "generator_distribution.png")
