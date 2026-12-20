import hashlib
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import yaml

from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA

from src.models.anomaly_detector import (
    AnomalyDetector
)

from src.utils.evaluation_metrics import (
    calculate_metrics
)


ROOT = Path(__file__).resolve().parents[1]

with open(
    ROOT / "configs/evaluation.yaml",
    encoding="utf-8"
) as file:

    config = yaml.safe_load(file)["evaluation"]


def file_hash(path):

    with open(path, "rb") as file:

        return hashlib.file_digest(
            file, "sha256"
        ).hexdigest()


def load_features(directory, split):

    path = ROOT / directory

    features = np.load(
        path / f"{split}_features.npy",
        allow_pickle=False
    )

    manifest = pd.read_csv(
        path / f"{split}_manifest.csv"
    )

    expected = pd.read_csv(
        ROOT / "data/splits"
        / f"clean_{split}.csv"
    )

    pd.testing.assert_frame_equal(
        manifest,
        expected
    )

    if len(features) != len(manifest):

        raise RuntimeError(
            "Feature count mismatch"
        )

    if not np.isfinite(features).all():

        raise RuntimeError(
            "Invalid feature values"
        )

    if split in ["train", "validation"]:

        if not manifest["label"].eq(0).all():

            raise RuntimeError(
                "Synthetic image found in fitting data"
            )

    return features, manifest


def evaluate_baseline(directory):

    train, _ = load_features(
        directory,
        "train"
    )

    validation, _ = load_features(
        directory,
        "validation"
    )

    preprocessing = Pipeline([
        ("scaler", StandardScaler()),
        (
            "pca",
            PCA(
                n_components=config["pca_variance"],
                svd_solver="full"
            )
        )
    ])

    # Fit using authentic training images only.

    train_reduced = preprocessing.fit_transform(
        train.astype(np.float64)
    )

    validation_reduced = preprocessing.transform(
        validation.astype(np.float64)
    )

    detector = AnomalyDetector(
        n_estimators=config["n_estimators"],
        max_samples=config["max_samples"],
        max_features=config["max_features"],
        contamination=config["contamination"],
        random_state=config["random_seed"],
        n_jobs=config["n_jobs"]
    )

    detector.fit(train_reduced)

    detector.calibrate(
        validation_reduced,
        config["target_false_positive_rate"]
    )

    # Load test features only after fitting.

    test, _ = load_features(
        directory,
        "test"
    )

    test_reduced = preprocessing.transform(
        test.astype(np.float64)
    )

    scores = detector.anomaly_scores(
        test_reduced
    )

    predictions = (
        scores > detector.threshold
    ).astype(int)

    return (
        scores,
        predictions,
        detector.threshold,
        int(train_reduced.shape[1])
    )


def main():

    print("=" * 60)
    print("VERIVISION AI - MODEL EVALUATION")
    print("=" * 60)

    output = ROOT / config["results_directory"]

    output.mkdir(
        parents=True,
        exist_ok=True
    )

    model_path = ROOT / config["anomaly_model"]

    with open(
        ROOT / "results/metrics/anomaly_summary.json",
        encoding="utf-8"
    ) as file:

        training_summary = json.load(file)

    if file_hash(model_path) != (
        training_summary["model_sha256"]
    ):

        raise RuntimeError(
            "Trained model checksum mismatch"
        )

    fusion_path = (
        ROOT / "artifacts/fusion/fusion_pipeline.joblib"
    )

    if file_hash(fusion_path) != (
        training_summary["fusion_pipeline_sha256"]
    ):

        raise RuntimeError(
            "Fusion pipeline checksum mismatch"
        )

    detector = joblib.load(model_path)

    # Fit both ablation baselines without test labels.

    print("\nEvaluating semantic-only model...")

    semantic_result = evaluate_baseline(
        config["semantic_directory"]
    )

    print("Evaluating forensic-only model...")

    forensic_result = evaluate_baseline(
        config["forensic_directory"]
    )

    print("Evaluating locked proposed model...")

    fused_test, manifest = load_features(
        config["fusion_directory"],
        "test"
    )

    labels = manifest["label"].to_numpy()

    proposed_scores = detector.anomaly_scores(
        fused_test
    )

    proposed_predictions = (
        proposed_scores > detector.threshold
    ).astype(int)

    proposed_result = (
        proposed_scores,
        proposed_predictions,
        detector.threshold,
        detector.feature_dim
    )

    models = {
        "Semantic-only": semantic_result,
        "Forensic-only": forensic_result,
        "Proposed fusion": proposed_result
    }

    comparison = []

    prediction_tables = []

    generator_results = []

    for model_name, result in models.items():

        scores, predictions, threshold, dimensions = result

        metrics = calculate_metrics(
            labels,
            predictions,
            scores
        )

        metrics["model"] = model_name

        metrics["threshold"] = float(threshold)

        metrics["feature_dimensions"] = dimensions

        comparison.append(metrics)

        table = manifest.copy()

        table["model"] = model_name

        table["anomaly_score"] = scores

        table["prediction"] = predictions

        prediction_tables.append(table)

        synthetic = table[
            table["label"] == 1
        ]

        for generator, group in synthetic.groupby(
            "generator"
        ):

            detected = int(
                group["prediction"].sum()
            )

            generator_results.append({
                "model": model_name,
                "generator": generator,
                "total_images": len(group),
                "detected_images": detected,
                "missed_images": len(group) - detected,
                "detection_rate": detected / len(group)
            })

        print("\n" + model_name)

        print(
            "Accuracy:",
            f"{metrics['accuracy'] * 100:.2f}%"
        )

        print(
            "Precision:",
            f"{metrics['precision'] * 100:.2f}%"
        )

        print(
            "Recall:",
            f"{metrics['recall'] * 100:.2f}%"
        )

        print(
            "F1-score:",
            f"{metrics['f1_score'] * 100:.2f}%"
        )

        print(
            "ROC-AUC:",
            f"{metrics['roc_auc']:.4f}"
        )

        print(
            "False positive rate:",
            f"{metrics['false_positive_rate'] * 100:.2f}%"
        )

    comparison_df = pd.DataFrame(comparison)

    comparison_df.to_csv(
        output / "model_comparison.csv",
        index=False
    )

    pd.concat(
        prediction_tables,
        ignore_index=True
    ).to_csv(
        output / "test_predictions.csv",
        index=False
    )

    pd.DataFrame(generator_results).to_csv(
        output / "generator_results.csv",
        index=False
    )

    # Format-only shortcut diagnostic.
    # This is deliberately not a legitimate detector.

    audit = pd.read_csv(
        ROOT / "results/metrics/preprocessing_audit.csv"
    )

    formats = (
        audit.set_index("image_path")
        .loc[manifest["image_path"], "format"]
        .to_numpy()
    )

    format_predictions = (
        formats == "PNG"
    ).astype(int)

    format_metrics = calculate_metrics(
        labels,
        format_predictions,
        format_predictions.astype(float)
    )

    format_table = manifest[
        ["image_path", "label"]
    ].copy()

    format_table["format"] = formats

    distribution = pd.crosstab(
        format_table["label"],
        format_table["format"]
    )

    distribution.to_csv(
        output / "format_distribution.csv"
    )

    summary = {
        "benchmark": "MS COCO and Synthbuster",
        "test_images": len(manifest),
        "authentic_images": int(
            np.sum(labels == 0)
        ),
        "synthetic_images": int(
            np.sum(labels == 1)
        ),
        "training_protocol": "authentic_only",
        "test_threshold_tuning": False,
        "model_sha256": file_hash(model_path),
        "fusion_pipeline_sha256": file_hash(
            fusion_path
        ),
        "test_manifest_sha256": file_hash(
            ROOT / "data/splits/clean_test.csv"
        ),
        "models": comparison,
        "format_only_diagnostic": format_metrics
    }

    with open(
        output / "evaluation_summary.json",
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            summary,
            file,
            indent=4
        )

    print("\nFORMAT-ONLY SHORTCUT DIAGNOSTIC")

    print(
        "PNG classified as synthetic:",
        f"{format_metrics['accuracy'] * 100:.2f}% accuracy"
    )

    print(
        "This is a dataset bias diagnostic, "
        "not a genuine AI image detector."
    )

    print("=" * 60)
    print("MODEL EVALUATION SUCCESSFUL")
    print("=" * 60)


if __name__ == "__main__":

    main()