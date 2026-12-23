import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]

CACHE = ROOT / "features_cache/optimization_v2"

METRICS = ROOT / "results/metrics/optimized_features"

FIGURES = ROOT / "results/figures/optimized_features"


def main():

    METRICS.mkdir(parents=True, exist_ok=True)

    FIGURES.mkdir(parents=True, exist_ok=True)

    manifest = pd.read_csv(
        CACHE / "train_manifest.csv"
    )

    assert set(manifest["label"]) == {0}
    assert set(manifest["split"]) == {"train"}

    originals = manifest[
        manifest["augmentation"] == "original"
    ]

    augmented = manifest[
        manifest["augmentation"] != "original"
    ]

    parent_lookup = dict(
        zip(
            originals["parent_id"],
            originals.index
        )
    )

    reference_indices = np.array([

        parent_lookup[parent]

        for parent in augmented["parent_id"]
    ])

    augmented_indices = augmented.index.to_numpy()

    matrix_groups = {

        "Semantic": np.load(
            CACHE / "semantic_train.npy"
        ),

        "Forensic": np.load(
            CACHE / "forensic_train.npy"
        )
    }

    stability_records = []

    feature_records = []

    for group, features in matrix_groups.items():

        if len(features) != len(manifest):

            raise RuntimeError(
                "Feature alignment mismatch"
            )

        original_features = features[
            originals.index
        ].astype(np.float64)

        scale = original_features.std(axis=0)

        active = scale > 1e-8

        safe_scale = np.where(
            active,
            scale,
            1.0
        )

        drift = np.abs(

            features[augmented_indices].astype(np.float64)

            - features[reference_indices].astype(np.float64)

        ) / safe_scale

        if not active.any():

            raise RuntimeError(
                f"No varying {group} features"
            )

        image_drift = drift[:, active].mean(axis=1)

        for condition in sorted(
            augmented["augmentation"].unique()
        ):

            mask = augmented[
                "augmentation"
            ].eq(condition).to_numpy()

            stability_records.append({

                "feature_group": group,

                "augmentation": condition,

                "paired_images": int(mask.sum()),

                "mean_standardized_drift": float(
                    image_drift[mask].mean()
                ),

                "median_standardized_drift": float(
                    np.median(image_drift[mask])
                )
            })

        for index in range(features.shape[1]):

            feature_records.append({

                "feature_group": group,

                "feature_index": index,

                "original_training_std": float(
                    scale[index]
                ),

                "mean_standardized_drift": float(
                    drift[:, index].mean()
                ),

                "median_standardized_drift": float(
                    np.median(drift[:, index])
                ),

                "near_constant": bool(
                    not active[index]
                )
            })

    stability = pd.DataFrame(
        stability_records
    )

    feature_details = pd.DataFrame(
        feature_records
    )

    stability.to_csv(
        METRICS / "transformation_stability.csv",
        index=False
    )

    feature_details.to_csv(
        METRICS / "feature_level_stability.csv",
        index=False
    )

    chart = stability.pivot(
        index="augmentation",
        columns="feature_group",
        values="median_standardized_drift"
    )

    chart.plot.barh(
        figsize=(11, 7),
        color=["#f59e0b", "#2563eb"]
    )

    plt.title(
        "Semantic and Forensic Feature Stability"
    )

    plt.xlabel(
        "Median standardized feature drift"
    )

    plt.ylabel("Image transformation")

    plt.tight_layout()

    plt.savefig(
        FIGURES / "transformation_stability.png",
        dpi=200,
        bbox_inches="tight"
    )

    plt.close()

    summary = {

        "training_originals": len(originals),

        "paired_augmented_images": len(augmented),

        "feature_dimensions_analyzed": len(
            feature_details
        ),

        "fit_reference": "original_training_images",

        "validation_used": False,

        "test_data_used": False,

        "method": (
            "Absolute feature difference normalized "
            "by original training standard deviation"
        )
    }

    with open(
        METRICS / "stability_summary.json",
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(summary, file, indent=4)

    print("=" * 65)

    print("FEATURE STABILITY ANALYSIS")

    print("=" * 65)

    print(stability.to_string(index=False))

    print(json.dumps(summary, indent=4))

    print("FEATURE STABILITY ANALYSIS SUCCESSFUL")


if __name__ == "__main__":
    main()