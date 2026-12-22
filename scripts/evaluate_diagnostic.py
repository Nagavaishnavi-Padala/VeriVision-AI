
import hashlib
import json
import math
import time

from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    balanced_accuracy_score,
)

from src.models.image_predictor import ImagePredictor


ROOT = Path(__file__).resolve().parents[1]

DATASET = ROOT / "data/diagnostic"

METRICS = ROOT / "results/metrics/diagnostic"

PRIVATE_OUTPUT = ROOT / "artifacts/diagnostic"

EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}

GROUPS = {
    "authentic/original": 0,
    "authentic/whatsapp": 0,
    "authentic/portraits": 0,
    "authentic/general": 0,
    "synthetic/chatgpt": 1,
    "synthetic/gemini": 1,
    "synthetic/other": 1,
}

MODEL_FILES = [
    ROOT / "artifacts/anomaly/isolation_forest.joblib",
    ROOT / "artifacts/fusion/fusion_pipeline.joblib",
]


def sha256_file(path):

    digest = hashlib.sha256()

    with path.open("rb") as file:

        for chunk in iter(
            lambda: file.read(1024 * 1024),
            b""
        ):

            digest.update(chunk)

    return digest.hexdigest()


def collect_images():

    records = []

    for group, label in GROUPS.items():

        directory = DATASET / group

        if not directory.exists():
            continue

        images = sorted(
            path
            for path in directory.rglob("*")
            if path.is_file()
            and path.suffix.lower() in EXTENSIONS
        )

        print(f"{group}: {len(images)} images")

        for path in images:

            records.append({
                "path": path,
                "category": group,
                "actual_label": label,
            })

    return records


def extract_score(result):

    if isinstance(result, dict):
        return float(result["anomaly_score"])

    return float(result.anomaly_score)


def calculate_metrics(frame):

    actual = frame["actual_label"]

    predicted = frame["predicted_label"]

    scores = frame["anomaly_score"]

    tn, fp, fn, tp = confusion_matrix(
        actual,
        predicted,
        labels=[0, 1]
    ).ravel()

    both_classes = actual.nunique() == 2

    return {
        "total_images": int(len(frame)),
        "authentic_images": int((actual == 0).sum()),
        "synthetic_images": int((actual == 1).sum()),

        "accuracy": float(
            accuracy_score(actual, predicted)
        ),

        "balanced_accuracy": float(
            balanced_accuracy_score(actual, predicted)
        ) if both_classes else None,

        "precision": float(
            precision_score(
                actual, predicted, zero_division=0
            )
        ),

        "recall": float(
            recall_score(
                actual, predicted, zero_division=0
            )
        ),

        "f1_score": float(
            f1_score(
                actual, predicted, zero_division=0
            )
        ),

        "roc_auc": float(
            roc_auc_score(actual, scores)
        ) if both_classes else None,

        "false_positive_rate": (
            float(fp / (fp + tn))
            if fp + tn else None
        ),

        "false_negative_rate": (
            float(fn / (fn + tp))
            if fn + tp else None
        ),

        "true_negatives": int(tn),
        "false_positives": int(fp),
        "false_negatives": int(fn),
        "true_positives": int(tp),
    }


def main():

    METRICS.mkdir(parents=True, exist_ok=True)

    PRIVATE_OUTPUT.mkdir(
        parents=True,
        exist_ok=True
    )

    print("=" * 65)
    print("VERIVISION AI - DIAGNOSTIC EVALUATION")
    print("=" * 65)

    images = collect_images()

    if not images:

        raise RuntimeError(
            "No diagnostic images found."
        )

    print("\nTotal images:", len(images))

    hashes_before = {
        path.relative_to(ROOT).as_posix():
        sha256_file(path)
        for path in MODEL_FILES
    }

    print("\nLoading existing prediction model...")

    predictor = ImagePredictor()

    threshold = float(predictor.threshold)

    print("Detection threshold:", threshold)

    records = []

    errors = []

    print("\nStarting batch evaluation...\n")

    for index, item in enumerate(images, start=1):

        path = item["path"]

        actual = item["actual_label"]

        start = time.perf_counter()

        try:

            result = predictor.predict_image(path)

            score = extract_score(result)

            if not math.isfinite(score):

                raise ValueError(
                    "Non-finite anomaly score"
                )

            predicted = int(score > threshold)

            elapsed = time.perf_counter() - start

            correct = actual == predicted

            record = {
                "image_id": f"IMG_{index:03d}",

                "filename": path.name,

                "relative_path": path.relative_to(
                    ROOT
                ).as_posix(),

                "category": item["category"],

                "actual_label": actual,

                "predicted_label": predicted,

                "actual_class": (
                    "Authentic"
                    if actual == 0
                    else "AI-generated"
                ),

                "predicted_class": (
                    "Likely authentic"
                    if predicted == 0
                    else "Potentially AI-generated"
                ),

                "anomaly_score": score,

                "threshold": threshold,

                "threshold_margin": (
                    score - threshold
                ),

                "correct": correct,

                "processing_time_seconds": round(
                    elapsed, 4
                ),
            }

            records.append(record)

            status = (
                "CORRECT" if correct else "INCORRECT"
            )

            print(
                f"[{index:02d}/{len(images)}] "
                f"{item['category']} | "
                f"Score: {score:.6f} | "
                f"{status}"
            )

        except Exception as error:

            errors.append({
                "filename": path.name,
                "category": item["category"],
                "error": str(error),
            })

            print(
                f"[ERROR] Image {index}: "
                f"{type(error).__name__}"
            )

    if not records:

        raise RuntimeError(
            "All diagnostic predictions failed."
        )

    frame = pd.DataFrame(records)

    # Detailed reports contain personal filenames.
    # Keep them inside the ignored artifacts directory.

    frame.to_csv(
        PRIVATE_OUTPUT / "diagnostic_predictions.csv",
        index=False
    )

    incorrect = frame.loc[
        ~frame["correct"]
    ]

    incorrect.to_csv(
        PRIVATE_OUTPUT / "misclassified_images.csv",
        index=False
    )

    frame.loc[
        (frame["actual_label"] == 0)
        & (frame["predicted_label"] == 1)
    ].to_csv(
        PRIVATE_OUTPUT / "false_positives.csv",
        index=False
    )

    frame.loc[
        (frame["actual_label"] == 1)
        & (frame["predicted_label"] == 0)
    ].to_csv(
        PRIVATE_OUTPUT / "false_negatives.csv",
        index=False
    )

    (
        PRIVATE_OUTPUT / "prediction_errors.json"
    ).write_text(
        json.dumps(errors, indent=4),
        encoding="utf-8"
    )

    overall = calculate_metrics(frame)

    categories = []

    for group, subset in frame.groupby("category"):

        correct_count = int(
            subset["correct"].sum()
        )

        categories.append({
            "category": group,

            "total_images": int(len(subset)),

            "correct_predictions": correct_count,

            "incorrect_predictions": int(
                len(subset) - correct_count
            ),

            "accuracy": float(
                subset["correct"].mean()
            ),

            "mean_anomaly_score": float(
                subset["anomaly_score"].mean()
            ),

            "minimum_anomaly_score": float(
                subset["anomaly_score"].min()
            ),

            "maximum_anomaly_score": float(
                subset["anomaly_score"].max()
            ),

            "standard_deviation": float(
                subset["anomaly_score"].std(ddof=0)
            ),
        })

    category_frame = pd.DataFrame(categories)

    category_frame.to_csv(
        METRICS / "category_performance.csv",
        index=False
    )

    hashes_after = {
        path.relative_to(ROOT).as_posix():
        sha256_file(path)
        for path in MODEL_FILES
    }

    unchanged = hashes_before == hashes_after

    if not unchanged:

        raise RuntimeError(
            "Model artifacts changed during evaluation."
        )

    summary = {
        "experiment": "Real-world diagnostic evaluation",

        "model_version": "v1.0.0",

        "threshold": threshold,

        "images_discovered": len(images),

        "images_evaluated": len(frame),

        "failed_images": len(errors),

        "metrics": overall,

        "category_performance": categories,

        "mean_processing_time_seconds": float(
            frame["processing_time_seconds"].mean()
        ),

        "artifact_integrity": {
            "before": hashes_before,
            "after": hashes_after,
            "unchanged": unchanged,
        },

        "model_retrained": False,

        "threshold_modified": False,

        "limitations": [
            "Small diagnostic dataset",
            "Imbalanced class distribution",
            "Only available generator groups evaluated",
            "Not an independent generalization benchmark",
            "Compression causality requires matched image pairs",
        ],
    }

    (
        METRICS / "diagnostic_summary.json"
    ).write_text(
        json.dumps(summary, indent=4),
        encoding="utf-8"
    )

    print("\n" + "=" * 65)
    print("DIAGNOSTIC RESULTS")
    print("=" * 65)

    for name in [
        "accuracy",
        "balanced_accuracy",
        "precision",
        "recall",
        "f1_score",
        "roc_auc",
        "false_positive_rate",
        "false_negative_rate",
    ]:

        value = overall[name]

        display = (
            f"{value * 100:.2f}%"
            if value is not None
            else "N/A"
        )

        print(
            f"{name.replace('_', ' ').title()}: "
            f"{display}"
        )

    print("\nCONFUSION MATRIX")

    print(
        "True negatives:",
        overall["true_negatives"]
    )

    print(
        "False positives:",
        overall["false_positives"]
    )

    print(
        "False negatives:",
        overall["false_negatives"]
    )

    print(
        "True positives:",
        overall["true_positives"]
    )

    print("\nCATEGORY PERFORMANCE")

    print(
        category_frame.to_string(index=False)
    )

    print("\nFailed images:", len(errors))

    print("Model artifacts unchanged:", unchanged)

    print("DIAGNOSTIC EVALUATION COMPLETED")


if __name__ == "__main__":

    main()
