import hashlib
import json
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
import yaml

from src.fusion.feature_fusion import (
    FeatureFusion
)


ROOT = Path(__file__).resolve().parents[1]

CONFIG_PATH = ROOT / "configs/fusion.yaml"

with open(
    CONFIG_PATH,
    encoding="utf-8"
) as file:

    config = yaml.safe_load(file)["fusion"]


def file_hash(path):

    with open(path, "rb") as file:

        return hashlib.file_digest(
            file,
            "sha256"
        ).hexdigest()


def main():

    start_time = time.time()

    print("=" * 60)
    print("VERIVISION AI - FEATURE FUSION")
    print("=" * 60)

    semantic_dir = (
        ROOT / config["semantic_directory"]
    )

    forensic_dir = (
        ROOT / config["forensic_directory"]
    )

    manifest_path = (
        ROOT / config["input_manifest"]
    )

    manifest = pd.read_csv(
        manifest_path
    )

    semantic_manifest = pd.read_csv(
        semantic_dir / "feature_manifest.csv"
    )

    forensic_manifest = pd.read_csv(
        forensic_dir / "feature_manifest.csv"
    )

    # Verify identical image ordering.

    pd.testing.assert_frame_equal(
        manifest,
        semantic_manifest
    )

    pd.testing.assert_frame_equal(
        manifest,
        forensic_manifest
    )

    print("[PASS] Feature manifest alignment")

    semantic_path = (
        semantic_dir / "semantic_features.npy"
    )

    forensic_path = (
        forensic_dir / "forensic_features.npy"
    )

    semantic = np.load(
        semantic_path,
        allow_pickle=False
    )

    forensic = np.load(
        forensic_path,
        allow_pickle=False
    )

    expected_semantic = (
        len(manifest),
        config["semantic_dim"]
    )

    expected_forensic = (
        len(manifest),
        config["forensic_dim"]
    )

    if semantic.shape != expected_semantic:

        raise RuntimeError(
            "Invalid semantic feature shape"
        )

    if forensic.shape != expected_forensic:

        raise RuntimeError(
            "Invalid forensic feature shape"
        )

    if not manifest["image_path"].is_unique:

        raise RuntimeError(
            "Duplicate image paths detected"
        )

    if not manifest["sha256"].is_unique:

        raise RuntimeError(
            "Duplicate image hashes detected"
        )

    print("Semantic feature shape:", semantic.shape)
    print("Forensic feature shape:", forensic.shape)

    train_mask = (
        manifest["split"].to_numpy() == "train"
    )

    validation_mask = (
        manifest["split"].to_numpy() == "validation"
    )

    train_labels = manifest.loc[
        train_mask, "label"
    ]

    validation_labels = manifest.loc[
        validation_mask, "label"
    ]

    if (
        len(train_labels) == 0
        or not train_labels.eq(0).all()
    ):

        raise RuntimeError(
            "Training split must contain authentic images only"
        )

    if (
        len(validation_labels) == 0
        or not validation_labels.eq(0).all()
    ):

        raise RuntimeError(
            "Validation split must contain authentic images only"
        )

    print("[PASS] Authentic-only training protocol")

    fusion = FeatureFusion(
        semantic_dim=config["semantic_dim"],
        forensic_dim=config["forensic_dim"],
        pca_variance=config["pca_variance"],
        balance_feature_groups=(
            config["balance_feature_groups"]
        ),
        random_seed=config["random_seed"]
    )

    print("\nFitting normalization and PCA...")
    print("Training images:", int(train_mask.sum()))

    # Fit exclusively on authentic training data.

    fusion.fit(
        semantic[train_mask],
        forensic[train_mask]
    )

    print("[PASS] Training-only fitting completed")

    print("\nTransforming all dataset splits...")

    combined = fusion.transform_before_pca(
        semantic,
        forensic
    ).astype(np.float32)

    reduced = fusion.transform(
        semantic,
        forensic
    )

    if combined.shape != (
        len(manifest),
        config["combined_dim"]
    ):

        raise RuntimeError(
            "Unexpected combined feature shape"
        )

    output = ROOT / config["output_directory"]

    output.mkdir(
        parents=True,
        exist_ok=True
    )

    np.save(
        output / "pre_pca_features.npy",
        combined
    )

    np.save(
        output / "fused_features.npy",
        reduced
    )

    manifest.to_csv(
        output / "feature_manifest.csv",
        index=False
    )

    split_summary = {}

    for split in [
        "train",
        "validation",
        "test"
    ]:

        mask = (
            manifest["split"].to_numpy() == split
        )

        split_features = reduced[mask]

        np.save(
            output / f"{split}_features.npy",
            split_features
        )

        manifest.loc[mask].to_csv(
            output / f"{split}_manifest.csv",
            index=False
        )

        split_summary[split] = {
            "images": int(mask.sum()),
            "feature_shape": list(
                split_features.shape
            )
        }

    artifact_dir = (
        ROOT / config["artifact_directory"]
    )

    artifact_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    pipeline_path = (
        artifact_dir / "fusion_pipeline.joblib"
    )

    joblib.dump(
        fusion,
        pipeline_path,
        compress=3
    )

    summary = {
        **fusion.model_information(),
        "total_images": len(manifest),
        "combined_feature_shape": list(
            combined.shape
        ),
        "fused_feature_shape": list(
            reduced.shape
        ),
        "dtype": str(reduced.dtype),
        "all_finite": bool(
            np.isfinite(reduced).all()
        ),
        "fit_split": "train",
        "fit_labels": [0],
        "manifest_sha256": file_hash(
            manifest_path
        ),
        "semantic_sha256": file_hash(
            semantic_path
        ),
        "forensic_sha256": file_hash(
            forensic_path
        ),
        "config_sha256": file_hash(
            CONFIG_PATH
        ),
        "pipeline_sha256": file_hash(
            pipeline_path
        ),
        "sklearn_version": sklearn.__version__,
        "execution_time_seconds": round(
            time.time() - start_time,
            2
        ),
        "splits": split_summary
    }

    summary_path = ROOT / config["summary_file"]

    summary_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    with open(
        summary_path,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            summary,
            file,
            indent=4
        )

    print("\nFEATURE FUSION SUMMARY")
    print("-" * 60)

    print("Combined feature shape:", combined.shape)
    print("Reduced feature shape:", reduced.shape)

    print(
        "Retained variance:",
        f"{summary['retained_variance'] * 100:.4f}%"
    )

    print(
        "Dimension reduction:",
        f"{summary['dimension_reduction_percent']:.2f}%"
    )

    print("All values finite:", summary["all_finite"])

    for split, info in split_summary.items():

        print(f"{split}: {info['feature_shape']}")

    print("\nSaved pipeline:", pipeline_path)

    print(
        "Execution time:",
        summary["execution_time_seconds"],
        "seconds"
    )

    print("=" * 60)
    print("FEATURE FUSION SUCCESSFUL")
    print("=" * 60)


if __name__ == "__main__":

    main()