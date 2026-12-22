
import json
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix
)

from src.models.image_predictor import (
    ImagePredictor,
    file_hash
)


ROOT = Path(__file__).resolve().parents[1]

CACHE = ROOT / "features_cache"

PRIVATE = ROOT / "artifacts/feature_analysis"

METRICS = ROOT / "results/metrics/feature_analysis"

DIAGNOSTIC = ROOT / "data/diagnostic"

MODEL_FILES = [
    ROOT / "artifacts/anomaly/isolation_forest.joblib",
    ROOT / "artifacts/anomaly/threshold.json",
    ROOT / "artifacts/fusion/fusion_pipeline.joblib"
]


def artifact_hashes():

    return {
        path.name: file_hash(path)
        for path in MODEL_FILES
    }


def load_reference_features(group):

    directory = CACHE / group

    manifest = pd.read_csv(
        directory / "feature_manifest.csv"
    )

    features = np.load(
        directory / f"{group}_features.npy"
    )

    if len(manifest) != len(features):

        raise RuntimeError(
            f"{group}: Manifest length mismatch"
        )

    labels = manifest["label"].astype(int)

    train_mask = (
        manifest["split"].eq("train")
        & labels.eq(0)
    )

    validation_mask = (
        manifest["split"].eq("validation")
        & labels.eq(0)
    )

    if not validation_mask.any():

        validation_mask = (
            manifest["split"].eq("val")
            & labels.eq(0)
        )

    train = features[train_mask.to_numpy()]

    validation = features[
        validation_mask.to_numpy()
    ]

    if len(train) == 0 or len(validation) == 0:

        raise RuntimeError(
            f"{group}: Missing reference features"
        )

    print(
        f"{group}: "
        f"Train={train.shape}, "
        f"Validation={validation.shape}"
    )

    return train, validation


def build_experimental_detector(
    train,
    validation,
    diagnostic
):

    scaler = StandardScaler()

    train_scaled = scaler.fit_transform(train)

    pca = PCA(
        n_components=0.95,
        svd_solver="full"
    )

    train_reduced = pca.fit_transform(
        train_scaled
    )

    validation_reduced = pca.transform(
        scaler.transform(validation)
    )

    diagnostic_reduced = pca.transform(
        scaler.transform(diagnostic)
    )

    detector = IsolationForest(
        n_estimators=200,
        max_samples=256,
        contamination="auto",
        random_state=42,
        n_jobs=-1
    )

    detector.fit(train_reduced)

    validation_scores = (
        -detector.score_samples(
            validation_reduced
        )
    )

    threshold = float(
        np.quantile(
            validation_scores,
            0.95
        )
    )

    scores = -detector.score_samples(
        diagnostic_reduced
    )

    return (
        scores,
        threshold,
        int(train_reduced.shape[1])
    )


def calculate_metrics(
    name,
    actual,
    scores,
    threshold,
    dimensions
):

    actual = np.asarray(actual)

    scores = np.asarray(scores)

    predicted = (
        scores > threshold
    ).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        actual,
        predicted,
        labels=[0, 1]
    ).ravel()

    return {
        "model": name,
        "images": int(len(actual)),
        "feature_dimensions": int(dimensions),
        "threshold": float(threshold),
        "accuracy": float(
            accuracy_score(actual, predicted)
        ),
        "balanced_accuracy": float(
            balanced_accuracy_score(
                actual, predicted
            )
        ),
        "precision": float(
            precision_score(
                actual,
                predicted,
                zero_division=0
            )
        ),
        "recall": float(
            recall_score(
                actual,
                predicted,
                zero_division=0
            )
        ),
        "f1_score": float(
            f1_score(
                actual,
                predicted,
                zero_division=0
            )
        ),
        "roc_auc": float(
            roc_auc_score(actual, scores)
        ),
        "false_positive_rate": float(
            fp / (fp + tn)
        ),
        "true_negatives": int(tn),
        "false_positives": int(fp),
        "false_negatives": int(fn),
        "true_positives": int(tp)
    }


def fused_scores(
    predictor,
    semantic,
    forensic
):

    fused = predictor.fusion.transform(
        semantic,
        forensic
    )

    return np.asarray(
        predictor.detector.anomaly_scores(
            fused
        )
    )


def main():

    print("=" * 65)
    print("VERIVISION AI - FEATURE INVESTIGATION")
    print("=" * 65)

    PRIVATE.mkdir(
        parents=True,
        exist_ok=True
    )

    METRICS.mkdir(
        parents=True,
        exist_ok=True
    )

    before = artifact_hashes()

    baseline = pd.read_csv(
        ROOT / "artifacts/diagnostic/"
        "diagnostic_predictions.csv"
    )

    predictor = ImagePredictor()

    semantic_vectors = []
    forensic_vectors = []
    original_scores = []

    records = []

    for index, row in baseline.iterrows():

        category = str(row["category"])

        path = (
            DIAGNOSTIC
            / category
            / str(row["filename"])
        )

        if not path.exists():

            raise FileNotFoundError(path)

        features = predictor.extract_features(
            path
        )

        semantic = np.asarray(
            features["semantic"]
        ).reshape(1, -1)

        forensic = np.asarray(
            features["forensic"]
        ).reshape(1, -1)

        prediction = predictor.predict_features(
            features["fused"]
        )

        semantic_vectors.append(semantic)

        forensic_vectors.append(forensic)

        original_scores.append(
            prediction["anomaly_score"]
        )

        records.append({
            "image_id": f"IMG_{index + 1:03d}",
            "category": category,
            "actual_label": int(
                row["actual_label"]
            )
        })

        print(
            f"[{index + 1:02d}/{len(baseline)}] "
            f"{category} | Features extracted"
        )

    semantic = np.vstack(semantic_vectors)

    forensic = np.vstack(forensic_vectors)

    original_scores = np.asarray(
        original_scores
    )

    frame = pd.DataFrame(records)

    actual = frame["actual_label"].to_numpy()

    assert semantic.shape == (len(frame), 384)

    assert forensic.shape == (len(frame), 72)

    assert np.isfinite(semantic).all()

    assert np.isfinite(forensic).all()

    if not np.allclose(
        original_scores,
        baseline["anomaly_score"].to_numpy(),
        rtol=1e-5,
        atol=1e-6
    ):

        raise RuntimeError(
            "Module 16 baseline scores changed"
        )

    np.save(
        PRIVATE / "semantic_features.npy",
        semantic
    )

    np.save(
        PRIVATE / "forensic_features.npy",
        forensic
    )

    print("\n[PASS] Diagnostic feature extraction")
    print("[PASS] Module 16 score consistency")

    semantic_train, semantic_val = (
        load_reference_features("semantic")
    )

    forensic_train, forensic_val = (
        load_reference_features("forensic")
    )

    print("\nBuilding experimental detectors...")

    semantic_scores, semantic_threshold, sd = (
        build_experimental_detector(
            semantic_train,
            semantic_val,
            semantic
        )
    )

    forensic_scores, forensic_threshold, fd = (
        build_experimental_detector(
            forensic_train,
            forensic_val,
            forensic
        )
    )

    configurations = [
        (
            "Semantic-only",
            semantic_scores,
            semantic_threshold,
            sd
        ),
        (
            "Forensic-only",
            forensic_scores,
            forensic_threshold,
            fd
        ),
        (
            "Existing fusion",
            original_scores,
            predictor.threshold,
            predictor.fusion.output_dim
        )
    ]

    comparison = []

    category_results = []

    for name, scores, threshold, dim in (
        configurations
    ):

        comparison.append(
            calculate_metrics(
                name,
                actual,
                scores,
                threshold,
                dim
            )
        )

        key = name.lower().replace(
            "-", "_"
        ).replace(" ", "_")

        frame[f"{key}_score"] = scores

        frame[f"{key}_prediction"] = (
            scores > threshold
        ).astype(int)

        for category in frame["category"].unique():

            mask = (
                frame["category"] == category
            ).to_numpy()

            predicted = (
                scores[mask] > threshold
            ).astype(int)

            category_results.append({
                "model": name,
                "category": category,
                "images": int(mask.sum()),
                "accuracy": float(
                    accuracy_score(
                        actual[mask],
                        predicted
                    )
                ),
                "mean_anomaly_score": float(
                    scores[mask].mean()
                )
            })

    # Feature-group mean replacement.

    semantic_mean = np.repeat(
        semantic_train.mean(
            axis=0,
            keepdims=True
        ),
        len(frame),
        axis=0
    )

    forensic_mean = np.repeat(
        forensic_train.mean(
            axis=0,
            keepdims=True
        ),
        len(frame),
        axis=0
    )

    semantic_replaced = fused_scores(
        predictor,
        semantic_mean,
        forensic
    )

    forensic_replaced = fused_scores(
        predictor,
        semantic,
        forensic_mean
    )

    frame["semantic_replacement_change"] = (
        original_scores - semantic_replaced
    )

    frame["forensic_replacement_change"] = (
        original_scores - forensic_replaced
    )

    frame["baseline_correct"] = (
        (original_scores > predictor.threshold)
        .astype(int) == actual
    )

    group_results = (
        frame.groupby("category")[
            [
                "semantic_replacement_change",
                "forensic_replacement_change"
            ]
        ]
        .mean()
        .reset_index()
    )

    # Feature deviation from authentic training.

    deviation_results = []

    for name, reference, observed in [
        ("Semantic", semantic_train, semantic),
        ("Forensic", forensic_train, forensic)
    ]:

        scaler = StandardScaler().fit(
            reference
        )

        standardized = np.abs(
            scaler.transform(observed)
        )

        mean_deviation = standardized.mean(
            axis=1
        )

        for category in frame["category"].unique():

            mask = (
                frame["category"] == category
            ).to_numpy()

            deviation_results.append({
                "feature_group": name,
                "category": category,
                "mean_absolute_z_score": float(
                    mean_deviation[mask].mean()
                )
            })

    frame.to_csv(
        PRIVATE / "individual_feature_analysis.csv",
        index=False
    )

    comparison_df = pd.DataFrame(comparison)

    comparison_df.to_csv(
        METRICS / "model_comparison.csv",
        index=False
    )

    pd.DataFrame(category_results).to_csv(
        METRICS / "category_comparison.csv",
        index=False
    )

    group_results.to_csv(
        METRICS / "feature_group_contribution.csv",
        index=False
    )

    pd.DataFrame(deviation_results).to_csv(
        METRICS / "feature_deviation.csv",
        index=False
    )

    after = artifact_hashes()

    if before != after:

        raise RuntimeError(
            "Original model artifacts changed"
        )

    summary = {
        "module": 17,
        "images": len(frame),
        "authentic_images": int(
            (actual == 0).sum()
        ),
        "synthetic_images": int(
            (actual == 1).sum()
        ),
        "semantic_dimensions": 384,
        "forensic_dimensions": 72,
        "models": comparison,
        "experimental_training": "authentic_only",
        "diagnostic_threshold_tuning": False,
        "deployed_model_retrained": False,
        "experimental_detectors_fitted": True,
        "artifact_integrity": {
            "before": before,
            "after": after,
            "unchanged": before == after
        },
        "limitations": [
            "Small diagnostic dataset",
            "Experimental detectors reconstructed",
            "Mean replacement is not causal attribution",
            "Diagnostic results are not independent final evaluation"
        ]
    }

    with open(
        METRICS / "feature_analysis_summary.json",
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            summary,
            file,
            indent=4
        )

    print("\nMODEL COMPARISON")

    print(
        comparison_df[
            [
                "model",
                "accuracy",
                "balanced_accuracy",
                "roc_auc",
                "recall",
                "false_positive_rate"
            ]
        ].to_string(index=False)
    )

    print("\nFEATURE GROUP CONTRIBUTION")

    print(
        group_results.to_string(
            index=False
        )
    )

    print("\n[PASS] Original model artifacts unchanged")

    print("FEATURE INVESTIGATION COMPLETED")


if __name__ == "__main__":
    main()
