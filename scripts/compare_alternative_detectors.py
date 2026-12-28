
import hashlib
import json
import time
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from sklearn.covariance import LedoitWolf
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler
from sklearn.svm import OneClassSVM


ROOT = Path(__file__).resolve().parents[1]

CACHE = ROOT / "features_cache" / "optimization_v2"

ARTIFACTS = ROOT / "artifacts" / "alternative_detectors_v2"

METRICS = (
    ROOT / "results" / "metrics"
    / "alternative_detectors_v2"
)

FIGURES = (
    ROOT / "results" / "figures"
    / "alternative_detectors_v2"
)

SEED = 42
TARGET_FPR = 0.05

GROUPS = [
    "semantic",
    "forensic",
    "fusion",
]

ALGORITHMS = [
    "isolation_forest",
    "one_class_svm",
    "knn",
    "mahalanobis",
]


def file_hash(path):
    digest = hashlib.sha256()

    with open(path, "rb") as file:
        for chunk in iter(
            lambda: file.read(1024 * 1024), b""
        ):
            digest.update(chunk)

    return digest.hexdigest()


def protected_hashes():
    paths = [
        ROOT / "artifacts/anomaly/isolation_forest.joblib",
        ROOT / "artifacts/anomaly/threshold.json",
        ROOT / "artifacts/fusion/fusion_pipeline.joblib",
        ROOT / "results/metrics/recovery_v2/frozen_candidate.json",
    ]

    paths.extend(
        (ROOT / "artifacts/recovery_v2").glob("*.joblib")
    )

    paths.extend(
        (ROOT / "artifacts/optimization_v2").glob("*.joblib")
    )

    return {
        str(path.relative_to(ROOT)): file_hash(path)
        for path in paths
    }


def load_authentic_data(split):
    manifest = pd.read_csv(
        CACHE / f"{split}_manifest.csv"
    )

    semantic = np.load(
        CACHE / f"semantic_{split}.npy"
    )

    forensic = np.load(
        CACHE / f"forensic_{split}.npy"
    )

    assert len(manifest) == len(semantic)
    assert len(manifest) == len(forensic)
    assert manifest["label"].eq(0).all()

    mask = manifest["augmentation"].eq(
        "original"
    ).to_numpy()

    selected = manifest.loc[mask].reset_index(drop=True)

    semantic = semantic[mask]
    forensic = forensic[mask]

    assert np.isfinite(semantic).all()
    assert np.isfinite(forensic).all()
    assert selected["parent_id"].is_unique

    return semantic, forensic, selected


def load_benchmark():
    semantic_dir = ROOT / "features_cache/semantic"
    forensic_dir = ROOT / "features_cache/forensic"

    sm = pd.read_csv(
        semantic_dir / "test_manifest.csv"
    )

    fm = pd.read_csv(
        forensic_dir / "test_manifest.csv"
    )

    columns = [
        "image_path",
        "sha256",
        "label",
    ]

    pd.testing.assert_frame_equal(
        sm[columns].reset_index(drop=True),
        fm[columns].reset_index(drop=True),
    )

    semantic = np.load(
        semantic_dir / "test_features.npy"
    )

    forensic = np.load(
        forensic_dir / "test_features.npy"
    )

    assert len(sm) == len(semantic) == len(forensic)
    assert set(sm["label"]) == {0, 1}

    assert np.isfinite(semantic).all()
    assert np.isfinite(forensic).all()

    return semantic, forensic, sm


def fit_preprocessor(semantic, forensic, group):
    processor = {"group": group}

    if group in ("semantic", "fusion"):
        processor["semantic_scaler"] = (
            StandardScaler().fit(semantic)
        )

    if group in ("forensic", "fusion"):
        processor["forensic_scaler"] = (
            StandardScaler().fit(forensic)
        )

    features = transform_groups(
        processor, semantic, forensic
    )

    processor["pca"] = PCA(
        n_components=0.95,
        svd_solver="full",
    ).fit(features)

    return processor


def transform_groups(processor, semantic, forensic):
    group = processor["group"]

    if group == "semantic":
        return processor[
            "semantic_scaler"
        ].transform(semantic)

    if group == "forensic":
        return processor[
            "forensic_scaler"
        ].transform(forensic)

    s = processor[
        "semantic_scaler"
    ].transform(semantic)

    f = processor[
        "forensic_scaler"
    ].transform(forensic)

    # Semantic-dominant feature fusion.
    s = s * np.sqrt(0.8 / s.shape[1])
    f = f * np.sqrt(0.2 / f.shape[1])

    return np.concatenate([s, f], axis=1)


def transform(processor, semantic, forensic):
    features = transform_groups(
        processor, semantic, forensic
    )

    return processor["pca"].transform(features)


def train_detector(algorithm, features):
    if algorithm == "isolation_forest":
        model = IsolationForest(
            n_estimators=200,
            max_samples=256,
            contamination="auto",
            random_state=SEED,
            n_jobs=-1,
        )

    elif algorithm == "one_class_svm":
        model = OneClassSVM(
            kernel="rbf",
            gamma="scale",
            nu=0.05,
            cache_size=512,
        )

    elif algorithm == "knn":
        model = NearestNeighbors(
            n_neighbors=10,
            metric="euclidean",
            algorithm="brute",
            n_jobs=-1,
        )

    elif algorithm == "mahalanobis":
        model = LedoitWolf()

    else:
        raise ValueError(algorithm)

    model.fit(features)

    return model


def anomaly_scores(model, algorithm, features):
    if algorithm == "isolation_forest":
        scores = -model.score_samples(features)

    elif algorithm == "one_class_svm":
        scores = -model.decision_function(features)

    elif algorithm == "knn":
        distances, _ = model.kneighbors(features)
        scores = distances.mean(axis=1)

    elif algorithm == "mahalanobis":
        scores = model.mahalanobis(features)

    else:
        raise ValueError(algorithm)

    scores = np.asarray(scores).reshape(-1)

    assert np.isfinite(scores).all()

    return scores


def calculate_metrics(labels, scores, threshold):
    predicted = (scores > threshold).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        labels,
        predicted,
        labels=[0, 1],
    ).ravel()

    return {
        "accuracy": accuracy_score(labels, predicted),
        "balanced_accuracy": balanced_accuracy_score(
            labels, predicted
        ),
        "precision": precision_score(
            labels, predicted, zero_division=0
        ),
        "recall": recall_score(
            labels, predicted, zero_division=0
        ),
        "f1_score": f1_score(
            labels, predicted, zero_division=0
        ),
        "roc_auc": roc_auc_score(labels, scores),
        "false_positive_rate": fp / (fp + tn),
        "true_negatives": int(tn),
        "false_positives": int(fp),
        "false_negatives": int(fn),
        "true_positives": int(tp),
    }


def create_dashboard(results):
    fig, axes = plt.subplots(
        2, 2, figsize=(16, 11)
    )

    charts = [
        ("balanced_accuracy", "Balanced Accuracy"),
        ("recall", "AI Detection Recall"),
        ("false_positive_rate", "False Positive Rate"),
        ("roc_auc", "ROC-AUC"),
    ]

    colors = {
        "semantic": "#2563eb",
        "forensic": "#f59e0b",
        "fusion": "#0d9488",
    }

    names = (
        results["algorithm"]
        + "\n"
        + results["feature_group"]
    )

    for ax, (column, title) in zip(
        axes.flat, charts
    ):
        values = results[column] * 100

        ax.bar(
            range(len(results)),
            values,
            color=[
                colors[group]
                for group in results["feature_group"]
            ],
        )

        ax.set_xticks(range(len(results)))
        ax.set_xticklabels(
            names,
            rotation=55,
            ha="right",
            fontsize=8,
        )

        ax.set_ylim(0, 105)
        ax.set_ylabel("Percentage")
        ax.set_title(title)
        ax.grid(axis="y", alpha=0.25)

        if column == "recall":
            ax.axhline(
                70, color="red", linestyle="--"
            )

        if column == "false_positive_rate":
            ax.axhline(
                10, color="red", linestyle="--"
            )

    fig.suptitle(
        "VeriVision AI - Alternative Anomaly Detectors\n"
        "Development Benchmark Comparison",
        fontsize=16,
        fontweight="bold",
    )

    fig.tight_layout()

    fig.savefig(
        FIGURES / "alternative_detectors_dashboard.png",
        dpi=180,
        bbox_inches="tight",
    )

    plt.close(fig)


def main():
    start = time.time()

    for directory in [ARTIFACTS, METRICS, FIGURES]:
        directory.mkdir(parents=True, exist_ok=True)

    print("=" * 65)
    print("VERIVISION AI - ALTERNATIVE ANOMALY DETECTORS")
    print("=" * 65)

    before = protected_hashes()

    train_s, train_f, train_m = load_authentic_data(
        "train"
    )

    val_s, val_f, val_m = load_authentic_data(
        "validation"
    )

    test_s, test_f, test_m = load_benchmark()

    assert not (
        set(train_m["parent_id"])
        & set(val_m["parent_id"])
    )

    assert not (
        set(train_m["sha256"])
        & set(test_m["sha256"])
    )

    assert not (
        set(val_m["sha256"])
        & set(test_m["sha256"])
    )

    labels = test_m["label"].to_numpy()

    print("Authentic training:", len(train_m))
    print("Authentic calibration:", len(val_m))
    print("Benchmark images:", len(test_m))

    results = []
    predictions = []

    for group in GROUPS:
        print(f"\nFEATURE GROUP: {group}")

        processor = fit_preprocessor(
            train_s, train_f, group
        )

        x_train = transform(
            processor, train_s, train_f
        )

        x_val = transform(
            processor, val_s, val_f
        )

        x_test = transform(
            processor, test_s, test_f
        )

        for algorithm in ALGORITHMS:
            name = f"{algorithm}__{group}"

            print(f"Training {name}...", flush=True)

            model = train_detector(
                algorithm, x_train
            )

            calibration_scores = anomaly_scores(
                model, algorithm, x_val
            )

            threshold = float(
                np.quantile(
                    calibration_scores,
                    1 - TARGET_FPR,
                )
            )

            scores = anomaly_scores(
                model, algorithm, x_test
            )

            metrics = calculate_metrics(
                labels, scores, threshold
            )

            row = {
                "model": name,
                "algorithm": algorithm,
                "feature_group": group,
                "dimensions": x_train.shape[1],
                "threshold": threshold,
                "calibration_fpr": float(
                    np.mean(
                        calibration_scores > threshold
                    )
                ),
                **metrics,
            }

            results.append(row)

            joblib.dump(
                {
                    "model": model,
                    "algorithm": algorithm,
                    "processor": processor,
                    "threshold": threshold,
                    "authentic_only_training": True,
                    "approved_for_deployment": False,
                },
                ARTIFACTS / f"{name}.joblib",
                compress=3,
            )

            for index, score in enumerate(scores):
                predictions.append({
                    "model": name,
                    "image_path": test_m.iloc[index][
                        "image_path"
                    ],
                    "actual_label": int(labels[index]),
                    "predicted_label": int(
                        score > threshold
                    ),
                    "anomaly_score": float(score),
                })

            print(
                f"[PASS] {name}: "
                f"Recall={metrics['recall']:.2%}, "
                f"FPR={metrics['false_positive_rate']:.2%}, "
                f"AUC={metrics['roc_auc']:.2%}"
            )

    results = pd.DataFrame(results)

    results.to_csv(
        METRICS / "detector_comparison.csv",
        index=False,
    )

    pd.DataFrame(predictions).to_csv(
        ARTIFACTS / "detector_predictions.csv",
        index=False,
    )

    ranked = results.sort_values(
        ["balanced_accuracy", "roc_auc"],
        ascending=False,
    )

    ranked.to_csv(
        METRICS / "detector_ranking.csv",
        index=False,
    )

    eligible = ranked[
        (ranked["recall"] >= 0.70)
        & (ranked["false_positive_rate"] <= 0.10)
    ]

    assert before == protected_hashes(), (
        "Protected artifacts changed"
    )

    summary = {
        "module": "21 Part 4",
        "training_images": len(train_m),
        "calibration_images": len(val_m),
        "benchmark_images": len(test_m),
        "models_evaluated": len(results),
        "authentic_only_training": True,
        "authentic_only_calibration": True,
        "synthetic_training_images": 0,
        "evaluation_type": "development_comparison",
        "independent_pilot_used": False,
        "fresh_independent_validation": False,
        "best_development_model": ranked.iloc[0]["model"],
        "models_meeting_targets": eligible[
            "model"
        ].tolist(),
        "protected_artifacts_unchanged": True,
        "approved_for_deployment": False,
        "elapsed_seconds": round(time.time() - start, 2),
    }

    with open(
        METRICS / "alternative_detectors_summary.json",
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(summary, file, indent=4)

    create_dashboard(results)

    print("\nFINAL MODEL COMPARISON")

    print(
        ranked[
            [
                "model",
                "balanced_accuracy",
                "recall",
                "false_positive_rate",
                "roc_auc",
            ]
        ].to_string(index=False)
    )

    print("\nSUMMARY")
    print(json.dumps(summary, indent=4))

    print("\n[PASS] Existing models preserved")
    print("ALTERNATIVE DETECTOR COMPARISON COMPLETED")


if __name__ == "__main__":
    main()

