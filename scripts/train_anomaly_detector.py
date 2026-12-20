import hashlib
import json
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
import yaml

from src.models.anomaly_detector import (
    AnomalyDetector
)


ROOT = Path(__file__).resolve().parents[1]

CONFIG_PATH = ROOT / "configs/anomaly.yaml"

with open(
    CONFIG_PATH,
    encoding="utf-8"
) as file:

    config = yaml.safe_load(file)["anomaly"]


def file_hash(path):

    with open(path, "rb") as file:

        return hashlib.file_digest(
            file,
            "sha256"
        ).hexdigest()


def load_split(directory, split):

    features = np.load(
        directory / f"{split}_features.npy",
        allow_pickle=False
    )

    manifest = pd.read_csv(
        directory / f"{split}_manifest.csv"
    )

    original = pd.read_csv(
        ROOT / "data/splits"
        / f"clean_{split}.csv"
    )

    pd.testing.assert_frame_equal(
        manifest,
        original
    )

    if len(features) != len(manifest):

        raise RuntimeError(
            f"{split}: Image count mismatch"
        )

    if not manifest["split"].eq(split).all():

        raise RuntimeError(
            f"{split}: Incorrect split assignment"
        )

    if not manifest["label"].eq(0).all():

        raise RuntimeError(
            f"{split}: Synthetic images detected"
        )

    if not np.isfinite(features).all():

        raise RuntimeError(
            f"{split}: Invalid features"
        )

    return features, manifest


def score_statistics(scores, threshold):

    return {
        "minimum": float(scores.min()),
        "maximum": float(scores.max()),
        "mean": float(scores.mean()),
        "std": float(scores.std()),
        "median": float(np.median(scores)),
        "q95": float(np.quantile(scores, 0.95)),
        "anomalous_count": int(
            np.sum(scores > threshold)
        ),
        "anomalous_fraction": float(
            np.mean(scores > threshold)
        )
    }


def main():

    start_time = time.time()

    print("=" * 60)
    print("VERIVISION AI - ANOMALY DETECTOR TRAINING")
    print("=" * 60)

    directory = ROOT / config["input_directory"]

    with open(
        ROOT / "results/metrics/fusion_summary.json",
        encoding="utf-8"
    ) as file:

        fusion_summary = json.load(file)

    fusion_pipeline_path = (
        ROOT
        / "artifacts/fusion/fusion_pipeline.joblib"
    )

    if file_hash(fusion_pipeline_path) != (
        fusion_summary["pipeline_sha256"]
    ):

        raise RuntimeError(
            "Fusion pipeline checksum mismatch"
        )

    train, train_manifest = load_split(
        directory,
        "train"
    )

    validation, validation_manifest = load_split(
        directory,
        "validation"
    )

    if train.shape[1] != fusion_summary["reduced_dim"]:

        raise RuntimeError(
            "Training feature dimension mismatch"
        )

    if validation.shape[1] != train.shape[1]:

        raise RuntimeError(
            "Validation feature dimension mismatch"
        )

    hashes = pd.concat([
        train_manifest["sha256"],
        validation_manifest["sha256"]
    ])

    if not hashes.is_unique:

        raise RuntimeError(
            "Duplicate hashes between training and validation"
        )

    print("[PASS] Feature alignment")
    print("[PASS] Authentic-only training and validation")
    print("[PASS] Fusion pipeline checksum")

    print("\nTraining features:", train.shape)
    print("Validation features:", validation.shape)

    detector = AnomalyDetector(
        n_estimators=config["n_estimators"],
        max_samples=config["max_samples"],
        max_features=config["max_features"],
        contamination=config["contamination"],
        random_state=config["random_state"],
        n_jobs=config["n_jobs"]
    )

    print("\nTraining Isolation Forest...")

    detector.fit(train)

    print("[PASS] Model training successful")

    print("\nCalibrating detection threshold...")

    threshold = detector.calibrate(
        validation,
        config["target_false_positive_rate"]
    )

    print("[PASS] Threshold calibration successful")

    train_scores = detector.anomaly_scores(
        train
    )

    validation_scores = detector.anomaly_scores(
        validation
    )

    train_predictions = detector.predict(
        train
    )

    validation_predictions = detector.predict(
        validation
    )

    artifact_dir = (
        ROOT / config["artifact_directory"]
    )

    artifact_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    model_path = (
        artifact_dir / "isolation_forest.joblib"
    )

    joblib.dump(
        detector,
        model_path,
        compress=3
    )

    threshold_path = (
        artifact_dir / "threshold.json"
    )

    threshold_information = {
        "threshold": threshold,
        "target_false_positive_rate": (
            config["target_false_positive_rate"]
        ),
        "calibration_samples": (
            detector.calibration_samples
        ),
        "calibration_rank": (
            detector.calibration_rank
        ),
        "score_direction": (
            "higher_is_more_anomalous"
        ),
        "prediction_rule": "score > threshold",
        "model_sha256": file_hash(model_path),
        "fusion_pipeline_sha256": file_hash(
            fusion_pipeline_path
        )
    }

    with open(
        threshold_path,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            threshold_information,
            file,
            indent=4
        )

    # Store training and calibration scores only.

    train_results = train_manifest[
        ["image_path", "split", "label"]
    ].copy()

    train_results["anomaly_score"] = train_scores

    train_results["prediction"] = train_predictions

    validation_results = validation_manifest[
        ["image_path", "split", "label"]
    ].copy()

    validation_results["anomaly_score"] = (
        validation_scores
    )

    validation_results["prediction"] = (
        validation_predictions
    )

    scores = pd.concat(
        [train_results, validation_results],
        ignore_index=True
    )

    scores_path = ROOT / config["scores_file"]

    scores_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    scores.to_csv(
        scores_path,
        index=False
    )

    summary = {
        **detector.model_information(),
        "fit_split": "train",
        "fit_labels": [0],
        "calibration_split": "validation",
        "calibration_labels": [0],
        "test_data_used": False,
        "train_scores": score_statistics(
            train_scores,
            threshold
        ),
        "validation_scores": score_statistics(
            validation_scores,
            threshold
        ),
        "model_sha256": file_hash(
            model_path
        ),
        "fusion_pipeline_sha256": file_hash(
            fusion_pipeline_path
        ),
        "train_features_sha256": file_hash(
            directory / "train_features.npy"
        ),
        "validation_features_sha256": file_hash(
            directory / "validation_features.npy"
        ),
        "config_sha256": file_hash(
            CONFIG_PATH
        ),
        "sklearn_version": sklearn.__version__,
        "execution_time_seconds": round(
            time.time() - start_time,
            2
        )
    }

    summary_path = ROOT / config["summary_file"]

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

    print("\nMODEL TRAINING SUMMARY")
    print("-" * 60)

    print("Algorithm:", summary["algorithm"])

    print(
        "Training images:",
        summary["training_samples"]
    )

    print(
        "Validation images:",
        summary["calibration_samples"]
    )

    print(
        "Input dimensions:",
        summary["feature_dim"]
    )

    print(
        "Isolation trees:",
        summary["n_estimators"]
    )

    print(
        "Anomaly threshold:",
        f"{threshold:.8f}"
    )

    print(
        "Target false positive rate:",
        f"{config['target_false_positive_rate'] * 100:.2f}%"
    )

    print(
        "Observed validation false positive rate:",
        f"{detector.validation_false_positive_rate * 100:.2f}%"
    )

    print(
        "Validation images flagged:",
        int(validation_predictions.sum())
    )

    print("Test data used: False")

    print("Saved model:", model_path)

    print(
        "Execution time:",
        summary["execution_time_seconds"],
        "seconds"
    )

    print("=" * 60)
    print("ANOMALY DETECTOR TRAINING SUCCESSFUL")
    print("=" * 60)


if __name__ == "__main__":

    main()