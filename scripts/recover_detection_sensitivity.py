
import json
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest

from src.models.image_predictor import (
    ImagePredictor,
    file_hash
)

from scripts.investigate_features import (
    artifact_hashes,
    load_reference_features,
    calculate_metrics
)

from scripts.evaluate_optimized_models import (
    load_manifest,
    load_original_test_features,
    extract_features
)


ROOT = Path(__file__).resolve().parents[1]

CACHE = ROOT / "features_cache/optimization_v2"

PRIVATE = ROOT / "artifacts/recovery_v2"

METRICS = ROOT / "results/metrics/recovery_v2"

LEGACY = ROOT / "artifacts/feature_analysis"

OLD_MODELS = ROOT / "artifacts/optimization_v2"

SEED = 42

EARLY_SEMANTIC_SHARE = 0.80

LATE_SEMANTIC_SHARE = 0.90


def require(condition, message):

    if not condition:
        raise RuntimeError(message)


def protected_hashes():

    hashes = artifact_hashes()

    for path in sorted(OLD_MODELS.glob("*.joblib")):

        hashes[f"optimization_v2/{path.name}"] = (
            file_hash(path)
        )

    return hashes


def validate_matrix(features, dimensions):

    features = np.asarray(features)

    require(
        features.ndim == 2
        and features.shape[1] == dimensions,
        f"Invalid feature shape: {features.shape}"
    )

    require(
        np.isfinite(features).all(),
        "Non-finite features detected"
    )

    return features


def load_expanded_split(split):

    summary_path = (
        ROOT
        / "results/metrics/optimized_models"
        / "training_summary.json"
    )

    with open(summary_path, encoding="utf-8") as file:

        summary = json.load(file)

    semantic_path = CACHE / f"semantic_{split}.npy"

    forensic_path = CACHE / f"forensic_{split}.npy"

    manifest_path = CACHE / f"{split}_manifest.csv"

    checksums = summary["feature_input_checksums"]

    for path in (
        semantic_path,
        forensic_path,
        manifest_path
    ):

        require(
            file_hash(path) == checksums[path.name],
            f"Feature checksum mismatch: {path.name}"
        )

    semantic = validate_matrix(
        np.load(semantic_path),
        384
    )

    forensic = validate_matrix(
        np.load(forensic_path),
        72
    )

    manifest = pd.read_csv(manifest_path)

    require(
        len(manifest) == len(semantic) == len(forensic),
        "Expanded feature alignment failed"
    )

    require(
        manifest["label"].astype(int).eq(0).all(),
        "Non-authentic training/calibration sample"
    )

    require(
        manifest["split"].eq(split).all(),
        "Incorrect dataset split"
    )

    return manifest, semantic, forensic


def fit_detector(features, weights=None):

    scaler = StandardScaler()

    scaled = scaler.fit_transform(features)

    if weights is not None:

        scaled = scaled * weights

    pca = PCA(
        n_components=0.95,
        svd_solver="full"
    )

    reduced = pca.fit_transform(scaled)

    forest = IsolationForest(
        n_estimators=200,
        max_samples=256,
        contamination="auto",
        random_state=SEED,
        n_jobs=-1
    )

    forest.fit(reduced)

    scores = -forest.score_samples(reduced)

    center = float(np.median(scores))

    scale = float(
        np.quantile(scores, 0.75)
        - np.quantile(scores, 0.25)
    )

    return {
        "scaler": scaler,
        "pca": pca,
        "forest": forest,
        "weights": weights,
        "score_center": center,
        "score_scale": max(scale, 1e-8),
        "dimensions": int(reduced.shape[1])
    }


def detector_scores(detector, features):

    scaled = detector["scaler"].transform(features)

    if detector["weights"] is not None:

        scaled = scaled * detector["weights"]

    reduced = detector["pca"].transform(scaled)

    return -detector["forest"].score_samples(reduced)


def standardized_scores(detector, features):

    scores = detector_scores(detector, features)

    return (
        scores - detector["score_center"]
    ) / detector["score_scale"]


def fit_candidates(semantic, forensic):

    semantic_model = fit_detector(semantic)

    forensic_model = fit_detector(forensic)

    weights = np.concatenate([
        np.full(
            384,
            np.sqrt(EARLY_SEMANTIC_SHARE / 384)
        ),
        np.full(
            72,
            np.sqrt(
                (1 - EARLY_SEMANTIC_SHARE) / 72
            )
        )
    ]).astype(np.float32)

    early_model = fit_detector(
        np.concatenate(
            [semantic, forensic],
            axis=1
        ),
        weights=weights
    )

    return {
        "semantic_only": {
            "mode": "semantic_only",
            "semantic": semantic_model,
            "dimensions": semantic_model["dimensions"]
        },
        "forensic_only": {
            "mode": "forensic_only",
            "forensic": forensic_model,
            "dimensions": forensic_model["dimensions"]
        },
        "early_fusion": {
            "mode": "early_fusion",
            "early": early_model,
            "dimensions": early_model["dimensions"]
        },
        "late_fusion": {
            "mode": "late_fusion",
            "semantic": semantic_model,
            "forensic": forensic_model,
            "semantic_share": LATE_SEMANTIC_SHARE,
            "dimensions": (
                semantic_model["dimensions"]
                + forensic_model["dimensions"]
            )
        }
    }


def candidate_scores(model, semantic, forensic):

    mode = model["mode"]

    if mode == "semantic_only":

        return detector_scores(
            model["semantic"],
            semantic
        )

    if mode == "forensic_only":

        return detector_scores(
            model["forensic"],
            forensic
        )

    if mode == "early_fusion":

        return detector_scores(
            model["early"],
            np.concatenate(
                [semantic, forensic],
                axis=1
            )
        )

    if mode == "late_fusion":

        semantic_scores = standardized_scores(
            model["semantic"],
            semantic
        )

        forensic_scores = standardized_scores(
            model["forensic"],
            forensic
        )

        share = model["semantic_share"]

        return (
            share * semantic_scores
            + (1 - share) * forensic_scores
        )

    raise ValueError(f"Unknown mode: {mode}")


def calibrate(model, semantic, forensic):

    scores = candidate_scores(
        model,
        semantic,
        forensic
    )

    return float(np.quantile(scores, 0.95))


def reproduce_module17(model, semantic, forensic, frame):

    historical = pd.read_csv(
        ROOT
        / "results/metrics/feature_analysis"
        / "model_comparison.csv"
    )

    historical = historical.loc[
        historical["model"].eq("Semantic-only")
    ].iloc[0]

    scores = candidate_scores(
        model,
        semantic,
        forensic
    )

    threshold = model["thresholds"][
        "original_validation"
    ]

    require(
        model["dimensions"]
        == int(historical["feature_dimensions"]),
        "Module 17 PCA dimensions changed"
    )

    require(
        np.isclose(
            threshold,
            historical["threshold"],
            rtol=1e-6,
            atol=1e-7
        ),
        "Module 17 threshold reproduction failed"
    )

    require(
        np.allclose(
            scores,
            frame["semantic_only_score"].to_numpy(),
            rtol=1e-6,
            atol=1e-7
        ),
        "Module 17 score reproduction failed"
    )

    actual = frame["actual_label"].astype(int).to_numpy()

    result = calculate_metrics(
        "module17_recovered",
        actual,
        scores,
        threshold,
        model["dimensions"]
    )

    for key in (
        "true_negatives",
        "false_positives",
        "false_negatives",
        "true_positives"
    ):

        require(
            result[key] == int(historical[key]),
            f"Historical metric mismatch: {key}"
        )

    print("\n[PASS] Module 17 semantic detector reproduced")

    print(f"Threshold: {threshold:.12f}")

    print(f"Accuracy: {result['accuracy']:.2%}")

    print(f"Recall: {result['recall']:.2%}")

    return result


def main():

    started = time.perf_counter()

    print("=" * 65)
    print("VERIVISION AI - DETECTION SENSITIVITY RECOVERY")
    print("=" * 65)

    PRIVATE.mkdir(parents=True, exist_ok=True)

    METRICS.mkdir(parents=True, exist_ok=True)

    before = protected_hashes()

    # Original Module 17 references.

    old_semantic_train, old_semantic_val = (
        load_reference_features("semantic")
    )

    old_forensic_train, old_forensic_val = (
        load_reference_features("forensic")
    )

    # Verify original semantic and forensic alignment.

    semantic_manifest = pd.read_csv(
        ROOT / "features_cache/semantic/feature_manifest.csv"
    )

    forensic_manifest = pd.read_csv(
        ROOT / "features_cache/forensic/feature_manifest.csv"
    )

    alignment_columns = [
        "image_path",
        "sha256",
        "label",
        "split"
    ]

    require(
        semantic_manifest[alignment_columns].equals(
            forensic_manifest[alignment_columns]
        ),
        "Original feature manifests are not aligned"
    )

    require(
        len(old_semantic_train)
        == len(old_forensic_train) == 3500,
        "Unexpected original training size"
    )

    require(
        len(old_semantic_val)
        == len(old_forensic_val) == 500,
        "Unexpected original validation size"
    )

    # Expanded Module 19 references.

    train_manifest, new_semantic_train, new_forensic_train = (
        load_expanded_split("train")
    )

    val_manifest, new_semantic_val, new_forensic_val = (
        load_expanded_split("validation")
    )

    require(
        not (
            set(train_manifest["parent_id"])
            & set(val_manifest["parent_id"])
        ),
        "Parent leakage between training and validation"
    )

    require(
        len(train_manifest) == 12400
        and len(val_manifest) == 2030,
        "Unexpected expanded dataset size"
    )

    original_mask = (
        train_manifest["augmentation"]
        .eq("original")
        .to_numpy()
    )

    require(
        int(original_mask.sum()) == 4300,
        "Unexpected expanded original count"
    )

    references = {
        "coco_original": (
            old_semantic_train,
            old_forensic_train
        ),
        "expanded_original": (
            new_semantic_train[original_mask],
            new_forensic_train[original_mask]
        ),
        "expanded_augmented": (
            new_semantic_train,
            new_forensic_train
        )
    }

    calibrations = {
        "original_validation": (
            old_semantic_val,
            old_forensic_val
        ),
        "expanded_validation": (
            new_semantic_val,
            new_forensic_val
        )
    }

    # Load the historical diagnostic cache in its saved order.

    diagnostic = pd.read_csv(
        LEGACY / "individual_feature_analysis.csv"
    )

    diagnostic_semantic = validate_matrix(
        np.load(LEGACY / "semantic_features.npy"),
        384
    )

    diagnostic_forensic = validate_matrix(
        np.load(LEGACY / "forensic_features.npy"),
        72
    )

    require(
        len(diagnostic)
        == len(diagnostic_semantic)
        == len(diagnostic_forensic)
        == 32,
        "Diagnostic cache alignment failed"
    )

    trained = {}

    calibration_records = []

    candidate_checksums = {}

    print("\nTRAINING RECOVERY CANDIDATES")

    for reference, (semantic, forensic) in references.items():

        print(f"\nReference: {reference}")

        print(f"Training images: {len(semantic)}")

        candidates = fit_candidates(
            semantic,
            forensic
        )

        for name, model in candidates.items():

            key = f"{reference}__{name}"

            model["name"] = key

            model["training_reference"] = reference

            model["training_images"] = len(semantic)

            model["thresholds"] = {}

            for policy, (sem_val, for_val) in calibrations.items():

                threshold = calibrate(
                    model,
                    sem_val,
                    for_val
                )

                model["thresholds"][policy] = threshold

                scores = candidate_scores(
                    model,
                    sem_val,
                    for_val
                )

                calibration_records.append({
                    "model": key,
                    "calibration": policy,
                    "images": len(scores),
                    "threshold": threshold,
                    "observed_fpr": float(
                        np.mean(scores > threshold)
                    )
                })

            trained[key] = model

            print(
                f"[PASS] {key} | "
                f"Dimensions: {model['dimensions']}"
            )

    # Confirm exact recovery before further evaluation.

    recovered = reproduce_module17(
        trained["coco_original__semantic_only"],
        diagnostic_semantic,
        diagnostic_forensic,
        diagnostic
    )

    for key, model in trained.items():

        path = PRIVATE / f"{key}.joblib"

        joblib.dump(model, path)

        candidate_checksums[path.name] = file_hash(path)

    # Reuse the same evaluation protocol and caches as Module 21.

    predictor = ImagePredictor()

    benchmark = load_manifest("clean_test.csv")

    external = load_manifest("external_test.csv")

    benchmark_semantic, benchmark_forensic = (
        load_original_test_features(benchmark)
    )

    external_semantic, external_forensic = extract_features(
        external,
        predictor,
        "Tiny_GenImage",
        "original"
    )

    jpeg_semantic, jpeg_forensic = extract_features(
        benchmark,
        predictor,
        "COCO_Synthbuster",
        "jpeg_95"
    )

    datasets = [
        (
            "Diagnostic",
            "original",
            diagnostic["actual_label"].astype(int).to_numpy(),
            diagnostic["category"].astype(str).to_numpy(),
            diagnostic_semantic,
            diagnostic_forensic
        ),
        (
            "COCO_Synthbuster",
            "original",
            benchmark["label"].astype(int).to_numpy(),
            None,
            benchmark_semantic,
            benchmark_forensic
        ),
        (
            "Tiny_GenImage",
            "original",
            external["label"].astype(int).to_numpy(),
            None,
            external_semantic,
            external_forensic
        ),
        (
            "COCO_Synthbuster",
            "jpeg_95",
            benchmark["label"].astype(int).to_numpy(),
            None,
            jpeg_semantic,
            jpeg_forensic
        )
    ]

    records = []

    categories = []

    private_predictions = []

    print("\nEVALUATING RECOVERY CANDIDATES")

    for dataset, condition, labels, cats, semantic, forensic in datasets:

        semantic = validate_matrix(semantic, 384)

        forensic = validate_matrix(forensic, 72)

        require(
            len(labels) == len(semantic) == len(forensic),
            f"Evaluation alignment failed: {dataset}"
        )

        for key, model in trained.items():

            scores = candidate_scores(
                model,
                semantic,
                forensic
            )

            require(
                np.isfinite(scores).all(),
                "Invalid anomaly scores"
            )

            for policy, threshold in model["thresholds"].items():

                row = calculate_metrics(
                    key,
                    labels,
                    scores,
                    threshold,
                    model["dimensions"]
                )

                row.update({
                    "dataset": dataset,
                    "condition": condition,
                    "calibration": policy,
                    "training_reference": model["training_reference"],
                    "configuration": model["mode"],
                    "training_images": model["training_images"]
                })

                records.append(row)

                predicted = (scores > threshold).astype(int)

                private_predictions.append(
                    pd.DataFrame({
                        "dataset": dataset,
                        "condition": condition,
                        "model": key,
                        "calibration": policy,
                        "sample_index": np.arange(len(labels)),
                        "actual_label": labels,
                        "score": scores,
                        "prediction": predicted
                    })
                )

                if cats is not None:

                    for category in np.unique(cats):

                        mask = cats == category

                        categories.append({
                            "dataset": dataset,
                            "model": key,
                            "calibration": policy,
                            "category": category,
                            "images": int(mask.sum()),
                            "correct_predictions": int(
                                np.sum(
                                    predicted[mask]
                                    == labels[mask]
                                )
                            ),
                            "flagged_images": int(
                                predicted[mask].sum()
                            ),
                            "accuracy": float(
                                np.mean(
                                    predicted[mask]
                                    == labels[mask]
                                )
                            )
                        })

        print(f"[PASS] {dataset} | {condition}")

    comparison = pd.DataFrame(records)

    comparison.to_csv(
        METRICS / "recovery_comparison.csv",
        index=False
    )

    pd.DataFrame(categories).to_csv(
        METRICS / "category_comparison.csv",
        index=False
    )

    pd.DataFrame(calibration_records).to_csv(
        METRICS / "calibration_comparison.csv",
        index=False
    )

    pd.concat(
        private_predictions,
        ignore_index=True
    ).to_csv(
        PRIVATE / "recovery_predictions.csv",
        index=False
    )

    after = protected_hashes()

    require(
        before == after,
        "Protected model artifacts changed"
    )

    summary = {
        "module": "21 Part 2",
        "training_references": {
            name: len(pair[0])
            for name, pair in references.items()
        },
        "trained_candidates": len(trained),
        "calibration_policies": len(calibrations),
        "evaluation_rows": len(records),
        "module17_reproduced": True,
        "module17_recovery": recovered,
        "early_semantic_share": EARLY_SEMANTIC_SHARE,
        "late_semantic_share": LATE_SEMANTIC_SHARE,
        "authentic_only_training": True,
        "authentic_only_calibration": True,
        "synthetic_data_used_for_training": False,
        "synthetic_data_used_for_calibration": False,
        "fresh_test_data_used": False,
        "evaluation_type": "development_comparison",
        "candidate_selected": False,
        "protected_artifacts_unchanged": before == after,
        "protected_artifact_checksums": before,
        "recovery_candidate_checksums": candidate_checksums,
        "execution_time_seconds": round(
            time.perf_counter() - started,
            2
        )
    }

    with open(
        METRICS / "recovery_summary.json",
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(summary, file, indent=4)

    print("\nDIAGNOSTIC COMPARISON")

    diagnostic_results = comparison.loc[
        comparison["dataset"].eq("Diagnostic")
    ]

    print(
        diagnostic_results[
            [
                "model",
                "calibration",
                "balanced_accuracy",
                "recall",
                "false_positive_rate",
                "roc_auc"
            ]
        ].to_string(index=False)
    )

    print("\n[PASS] Existing model artifacts unchanged")

    print("DETECTION SENSITIVITY RECOVERY COMPLETED")


if __name__ == "__main__":
    main()
