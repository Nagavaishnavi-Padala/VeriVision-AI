import hashlib

from pathlib import Path

import numpy as np
import pandas as pd


def analyze_cached_features(
    predictor,
    image_path,
    project_root,
    config
):

    root = Path(project_root)

    image_path = Path(image_path).resolve()

    semantic_dir = (
        root /
        config["paths"]["semantic_cache"]
    )

    forensic_dir = (
        root /
        config["paths"]["forensic_cache"]
    )

    required_files = [
        semantic_dir / "feature_manifest.csv",
        forensic_dir / "feature_manifest.csv",
        semantic_dir / "semantic_features.npy",
        forensic_dir / "forensic_features.npy",
        semantic_dir / "train_features.npy",
        forensic_dir / "train_features.npy",
    ]

    if not all(
        path.exists() for path in required_files
    ):

        return None

    semantic_manifest = pd.read_csv(
        semantic_dir / "feature_manifest.csv"
    )

    forensic_manifest = pd.read_csv(
        forensic_dir / "feature_manifest.csv"
    )

    columns = [
        "image_path",
        "sha256",
        "label",
        "split"
    ]

    if not semantic_manifest[columns].equals(
        forensic_manifest[columns]
    ):

        raise RuntimeError(
            "Semantic and forensic manifests do not match"
        )

    digest = hashlib.sha256(
        image_path.read_bytes()
    ).hexdigest()

    matches = np.flatnonzero(
        semantic_manifest[
            "sha256"
        ].astype(str).to_numpy() == digest
    )

    if len(matches) == 0:

        # Arbitrary uploaded images do not have
        # cached dataset feature vectors.
        return None

    index = int(matches[0])

    semantic_features = np.load(
        semantic_dir / "semantic_features.npy",
        mmap_mode="r"
    )

    forensic_features = np.load(
        forensic_dir / "forensic_features.npy",
        mmap_mode="r"
    )

    semantic_train = np.load(
        semantic_dir / "train_features.npy"
    )

    forensic_train = np.load(
        forensic_dir / "train_features.npy"
    )

    if (
        len(semantic_features)
        != len(semantic_manifest)
        or len(forensic_features)
        != len(forensic_manifest)
    ):

        raise RuntimeError(
            "Feature cache length mismatch"
        )

    semantic = np.asarray(
        semantic_features[index:index + 1]
    )

    forensic = np.asarray(
        forensic_features[index:index + 1]
    )

    semantic_mean = semantic_train.mean(
        axis=0,
        keepdims=True
    )

    forensic_mean = forensic_train.mean(
        axis=0,
        keepdims=True
    )

    def score(semantic_vector, forensic_vector):

        fused = predictor.fusion.transform(
            semantic_vector,
            forensic_vector
        )

        return float(
            predictor.detector.anomaly_scores(
                fused
            )[0]
        )

    full_score = score(
        semantic,
        forensic
    )

    semantic_replaced_score = score(
        semantic_mean,
        forensic
    )

    forensic_replaced_score = score(
        semantic,
        forensic_mean
    )

    return {
        "method": "authentic_training_mean_replacement",
        "semantic_dimensions": int(
            semantic.shape[1]
        ),
        "forensic_dimensions": int(
            forensic.shape[1]
        ),
        "full_score": full_score,
        "semantic_replaced_score": (
            semantic_replaced_score
        ),
        "forensic_replaced_score": (
            forensic_replaced_score
        ),
        "semantic_score_change": (
            full_score - semantic_replaced_score
        ),
        "forensic_score_change": (
            full_score - forensic_replaced_score
        ),
    }