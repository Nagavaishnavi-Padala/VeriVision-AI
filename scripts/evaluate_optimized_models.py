import hashlib
import json
import tempfile
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

from PIL import Image, ImageOps

from tqdm import tqdm

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    balanced_accuracy_score,
    roc_auc_score,
    average_precision_score,
    confusion_matrix
)

from src.models.image_predictor import ImagePredictor

from scripts.extend_authentic_dataset import (
    file_hash,
    model_snapshot
)


ROOT = Path(__file__).resolve().parents[1]

CACHE = ROOT / "features_cache/optimization_evaluation"

ARTIFACTS = ROOT / "artifacts/optimization_evaluation"

MODELS = ROOT / "artifacts/optimization_v2"

METRICS = ROOT / "results/metrics/optimization_evaluation"

FIGURES = ROOT / "results/figures/optimization_evaluation"

FORMATS = {
    ".jpg",
    ".jpeg",
    ".png",
    ".webp"
}


def load_models():

    with open(

        ROOT /
        "results/metrics/optimized_models/"
        "training_summary.json",

        encoding="utf-8"

    ) as file:

        summary = json.load(file)

    if model_snapshot() != summary[
        "original_model_checksums"
    ]:

        raise RuntimeError("Original model artifacts changed")

    if file_hash(

        ROOT /
        "src/models/optimized_detector.py"

    ) != summary["detector_source_sha256"]:

        raise RuntimeError("Optimized detector source changed")

    models = {}

    for name, checksum in summary[
        "candidate_model_checksums"
    ].items():

        path = MODELS / f"{name}.joblib"

        if file_hash(path) != checksum:

            raise RuntimeError(
                f"Model checksum mismatch: {name}"
            )

        models[name] = joblib.load(path)

    return models, summary


def load_manifest(filename):

    df = pd.read_csv(
        ROOT / "data/splits" / filename
    )

    if set(df["label"]) != {0, 1}:

        raise RuntimeError(
            "Both image classes are required"
        )

    df["category"] = np.where(

        df["label"] == 0,

        "authentic",

        df["generator"].astype(str)
    )

    return df.reset_index(drop=True)


def diagnostic_manifest():

    directory = ROOT / "data/diagnostic"

    records = []

    for path in sorted(directory.rglob("*")):

        if (
            not path.is_file()
            or path.suffix.lower() not in FORMATS
        ):

            continue

        parts = path.relative_to(directory).parts

        if parts[0] not in [
            "authentic",
            "synthetic"
        ]:

            continue

        records.append({

            "image_path": path.relative_to(
                ROOT
            ).as_posix(),

            "sha256": file_hash(path),

            "label": int(parts[0] == "synthetic"),

            "category": "/".join(parts[:-1])
        })

    df = pd.DataFrame(records)

    if set(df["label"]) != {0, 1}:

        raise RuntimeError(
            "Diagnostic dataset is incomplete"
        )

    return df


def load_original_test_features(manifest):

    semantic_dir = (
        ROOT / "features_cache/semantic"
    )

    forensic_dir = (
        ROOT / "features_cache/forensic"
    )

    with open(

        ROOT /
        "results/metrics/fusion_summary.json",

        encoding="utf-8"

    ) as file:

        summary = json.load(file)

    columns = [
        "image_path",
        "sha256",
        "label"
    ]

    matrices = []

    for directory, group, dimension in [

        (semantic_dir, "semantic", 384),

        (forensic_dir, "forensic", 72)
    ]:

        feature_manifest = pd.read_csv(

            directory / "feature_manifest.csv"
        )

        path = directory / f"{group}_features.npy"

        if file_hash(path) != summary[
            f"{group}_sha256"
        ]:

            raise RuntimeError(

                f"Original {group} feature cache changed"
            )

        full = np.load(
            path,
            mmap_mode="r"
        )

        mask = feature_manifest[
            "split"
        ].eq("test").to_numpy()

        selected_manifest = feature_manifest.loc[
            mask
        ].reset_index(drop=True)

        if not selected_manifest[columns].equals(
            manifest[columns]
        ):

            raise RuntimeError(
                "Original test manifest mismatch"
            )

        features = np.asarray(full[mask])

        if features.shape != (
            len(manifest),
            dimension
        ):

            raise RuntimeError(
                "Incorrect feature dimensions"
            )

        matrices.append(features)

    return matrices[0], matrices[1]


def extract_features(
    manifest,
    predictor,
    dataset,
    condition
):

    path = CACHE / f"{dataset}_{condition}.npz"

    identity_data = {

        "manifest_sha256": hashlib.sha256(

            manifest.to_csv(
                index=False
            ).encode("utf-8")

        ).hexdigest(),

        "condition": condition,

        "semantic_extractor": file_hash(

            ROOT /
            "src/features/semantic_extractor.py"
        ),

        "forensic_extractor": file_hash(

            ROOT /
            "src/features/forensic_extractor.py"
        ),

        "preprocessor": file_hash(

            ROOT /
            "src/preprocessing/image_processor.py"
        ),

        "semantic_config": file_hash(

            ROOT / "configs/semantic.yaml"
        ),

        "forensic_config": file_hash(

            ROOT / "configs/forensic.yaml"
        ),

        "model_revision": getattr(

            predictor.semantic_extractor.model.config,

            "_commit_hash",

            None
        )
    }

    identity = json.dumps(
        identity_data,
        sort_keys=True
    )

    count = len(manifest)

    semantic = np.zeros(

        (count, 384),

        dtype=np.float32
    )

    forensic = np.zeros(

        (count, 72),

        dtype=np.float32
    )

    completed = np.zeros(
        count,
        dtype=bool
    )

    if path.exists():

        with np.load(path) as saved:

            if saved["identity"].item() != identity:

                raise RuntimeError(
                    "Incompatible evaluation checkpoint"
                )

            semantic = saved["semantic"]
            forensic = saved["forensic"]
            completed = saved["completed"]

        if (

            semantic.shape != (count, 384)

            or forensic.shape != (count, 72)

            or completed.shape != (count,)

            or completed.dtype != bool

        ):

            raise RuntimeError(
                "Invalid evaluation checkpoint"
            )

    def save():

        temporary = path.with_suffix(".tmp.npz")

        np.savez_compressed(

            temporary,

            semantic=semantic,

            forensic=forensic,

            completed=completed,

            identity=identity
        )

        temporary.replace(path)

    try:

        with tempfile.TemporaryDirectory(
            dir=ARTIFACTS
        ) as temporary_directory:

            temporary_directory = Path(
                temporary_directory
            )

            for index, row in enumerate(

                tqdm(

                    manifest.itertuples(index=False),

                    total=count,

                    desc=f"{dataset}: {condition}"
                )
            ):

                source = ROOT / row.image_path

                if file_hash(source) != row.sha256:

                    raise RuntimeError(
                        f"Source image changed: {source}"
                    )

                if completed[index]:

                    continue

                image_path = source

                if condition == "jpeg_95":

                    image_path = (

                        temporary_directory /

                        "controlled.jpg"
                    )

                    with Image.open(source) as original:

                        image = ImageOps.exif_transpose(

                            original

                        ).convert("RGB")

                        image.save(

                            image_path,

                            format="JPEG",

                            quality=95,

                            subsampling=0
                        )

                features = predictor.extract_features(
                    image_path
                )

                semantic[index] = np.asarray(

                    features["semantic"]

                ).reshape(384)

                forensic[index] = np.asarray(

                    features["forensic"]

                ).reshape(72)

                if (

                    not np.isfinite(
                        semantic[index]
                    ).all()

                    or not np.isfinite(
                        forensic[index]
                    ).all()
                ):

                    raise RuntimeError(
                        "Invalid extracted features"
                    )

                completed[index] = True

                if (index + 1) % 100 == 0:

                    save()

    finally:

        save()

    if not completed.all():

        raise RuntimeError(
            "Evaluation extraction incomplete"
        )

    if (

        not np.isfinite(semantic).all()

        or not np.isfinite(forensic).all()

    ):

        raise RuntimeError("Invalid evaluation cache values")

    return semantic, forensic


def calculate_metrics(
    labels,
    scores,
    threshold
):

    predictions = (
        scores > threshold
    ).astype(int)

    tn, fp, fn, tp = confusion_matrix(

        labels,

        predictions,

        labels=[0, 1]

    ).ravel()

    return {

        "images": len(labels),

        "accuracy": float(

            accuracy_score(
                labels, predictions
            )
        ),

        "balanced_accuracy": float(

            balanced_accuracy_score(
                labels, predictions
            )
        ),

        "precision": float(

            precision_score(

                labels,
                predictions,
                zero_division=0
            )
        ),

        "recall": float(

            recall_score(

                labels,
                predictions,
                zero_division=0
            )
        ),

        "f1_score": float(

            f1_score(

                labels,
                predictions,
                zero_division=0
            )
        ),

        "roc_auc": float(

            roc_auc_score(
                labels, scores
            )
        ),

        "average_precision": float(

            average_precision_score(
                labels, scores
            )
        ),

        "false_positive_rate": float(

            fp / (tn + fp)
        ),

        "specificity": float(

            tn / (tn + fp)
        ),

        "true_negatives": int(tn),

        "false_positives": int(fp),

        "false_negatives": int(fn),

        "true_positives": int(tp),

        "threshold": float(threshold)
    }


def evaluate_dataset(

    manifest,

    semantic,

    forensic,

    dataset,

    condition,

    predictor,

    models,

    comparison,

    subgroups,

    details
):

    labels = manifest["label"].to_numpy()

    combined = np.concatenate(

        [semantic, forensic],

        axis=1
    )

    original_fused = predictor.fusion.transform(

        semantic,

        forensic
    )

    baseline_scores = predictor.detector.anomaly_scores(

        original_fused
    )

    candidates = [

        (

            "original_fusion",

            "image",

            baseline_scores,

            predictor.threshold
        )
    ]

    for name, model in models.items():

        scores = model.anomaly_scores(
            combined
        )

        candidates.extend([

            (
                name,
                "image",
                scores,
                model.threshold
            ),

            (
                name,
                "parent",
                scores,
                model.parent_threshold
            )
        ])

    for name, policy, scores, threshold in candidates:

        report = calculate_metrics(

            labels,
            scores,
            threshold
        )

        report.update({

            "dataset": dataset,

            "condition": condition,

            "model": name,

            "policy": policy
        })

        comparison.append(report)

        scored = manifest[

            [
                "image_path",
                "sha256",
                "label",
                "category"
            ]

        ].copy()

        scored["dataset"] = dataset
        scored["condition"] = condition
        scored["model"] = name
        scored["policy"] = policy
        scored["score"] = scores
        scored["threshold"] = threshold

        scored["prediction"] = (

            scores > threshold

        ).astype(int)

        details.append(scored)

        for (category, label), group in scored.groupby(

            ["category", "label"]
        ):

            subgroups.append({

                "dataset": dataset,

                "condition": condition,

                "model": name,

                "policy": policy,

                "category": category,

                "actual_label": int(label),

                "images": len(group),

                "flagged_images": int(
                    group["prediction"].sum()
                ),

                "correct_predictions": int(

                    (
                        group["prediction"]
                        == group["label"]
                    ).sum()
                ),

                "flagged_rate": float(

                    group["prediction"].mean()
                ),

                "accuracy": float(

                    (
                        group["prediction"]
                        == group["label"]
                    ).mean()
                )
            })


def dashboard(comparison):

    selected = comparison[

        comparison["model"].isin([

            "original_fusion",

            "semantic_only",

            "stability_aware"
        ])

        & comparison["policy"].eq("image")

    ].copy()

    selected["benchmark"] = (

        selected["dataset"]

        + " / "

        + selected["condition"]
    )

    fig, axes = plt.subplots(

        1, 3,

        figsize=(18, 7)
    )

    for axis, metric, title in zip(

        axes,

        [

            "roc_auc",

            "recall",

            "false_positive_rate"
        ],

        [

            "ROC-AUC",

            "AI Detection Recall",

            "Authentic False Positive Rate"
        ]
    ):

        chart = selected.pivot(

            index="benchmark",

            columns="model",

            values=metric
        ) * 100

        chart.plot.barh(

            ax=axis,

            legend=False
        )

        axis.set_title(title)

        axis.set_xlim(0, 105)

        axis.set_xlabel("Percentage (%)")

        axis.set_ylabel("")

    handles, labels = axes[0].get_legend_handles_labels()

    fig.legend(

        handles,

        labels,

        loc="lower center",

        ncol=3
    )

    fig.suptitle(

        "VeriVision AI - Optimized Model Evaluation",

        fontsize=20,

        fontweight="bold"
    )

    fig.tight_layout(
        rect=[0, 0.08, 1, 0.94]
    )

    fig.savefig(

        FIGURES / "evaluation_comparison.png",

        dpi=200,

        bbox_inches="tight"
    )

    plt.close(fig)


def main():

    started = time.perf_counter()

    for directory in [

        CACHE,
        ARTIFACTS,
        METRICS,
        FIGURES

    ]:

        directory.mkdir(

            parents=True,

            exist_ok=True
        )

    print("=" * 65)

    print("VERIVISION AI - OPTIMIZED MODEL EVALUATION")

    print("=" * 65)

    old_models = model_snapshot()

    models, training_summary = load_models()

    predictor = ImagePredictor()

    benchmark = load_manifest(
        "clean_test.csv"
    )

    external = load_manifest(
        "external_test.csv"
    )

    diagnostic = diagnostic_manifest()

    comparison = []

    subgroups = []

    details = []

    evaluations = [

        (
            "COCO_Synthbuster",
            "original",
            benchmark
        ),

        (
            "Tiny_GenImage",
            "original",
            external
        ),

        (
            "Diagnostic",
            "original",
            diagnostic
        ),

        (
            "COCO_Synthbuster",
            "jpeg_95",
            benchmark
        )
    ]

    for dataset, condition, manifest in evaluations:

        print(
            f"\nEvaluating {dataset}: {condition}"
        )

        print("Images:", len(manifest))

        if (

            dataset == "COCO_Synthbuster"

            and condition == "original"
        ):

            semantic, forensic = (

                load_original_test_features(
                    manifest
                )
            )

        else:

            semantic, forensic = extract_features(

                manifest,

                predictor,

                dataset,

                condition
            )

        evaluate_dataset(

            manifest,

            semantic,

            forensic,

            dataset,

            condition,

            predictor,

            models,

            comparison,

            subgroups,

            details
        )

    if old_models != model_snapshot():

        raise RuntimeError("Original model changed")

    for name, expected in training_summary[

        "candidate_model_checksums"

    ].items():

        if file_hash(

            MODELS / f"{name}.joblib"

        ) != expected:

            raise RuntimeError(
                f"Candidate model changed: {name}"
            )

    comparison_df = pd.DataFrame(comparison)

    comparison_df.to_csv(

        METRICS / "evaluation_comparison.csv",

        index=False
    )

    pd.DataFrame(subgroups).to_csv(

        METRICS / "category_comparison.csv",

        index=False
    )

    pd.concat(

        details,

        ignore_index=True

    ).to_csv(

        ARTIFACTS / "evaluation_predictions.csv",

        index=False
    )

    summary = {

        "module": "21 Part 1",

        "benchmark_images": len(benchmark),

        "external_images": len(external),

        "diagnostic_images": len(diagnostic),

        "controlled_jpeg_images": len(benchmark),

        "models_evaluated": len(models) + 1,

        "model_retrained": False,

        "threshold_modified": False,

        "original_model_unchanged": True,

        "candidate_models_unchanged": True,

        "primary_candidate": "stability_aware",

        "primary_policy": "image",

        "fresh_independent_evaluation": False,

        "execution_time_seconds": round(

            time.perf_counter() - started,

            2
        )
    }

    with open(

        METRICS / "evaluation_summary.json",

        "w",

        encoding="utf-8"

    ) as file:

        json.dump(
            summary,
            file,
            indent=4
        )

    dashboard(comparison_df)

    print("\nEVALUATION COMPARISON")

    print(

        comparison_df[

            [

                "dataset",

                "condition",

                "model",

                "policy",

                "accuracy",

                "recall",

                "roc_auc",

                "false_positive_rate"
            ]

        ].to_string(index=False)
    )

    print("\nOPTIMIZED EVALUATION SUCCESSFUL")


if __name__ == "__main__":
    main()