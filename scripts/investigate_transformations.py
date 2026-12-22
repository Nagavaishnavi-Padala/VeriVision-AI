
import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.models.image_predictor import (
    ImagePredictor,
    file_hash
)

from src.preprocessing.robustness_transforms import (
    CONDITIONS,
    transform_image
)


ROOT = Path(__file__).resolve().parents[1]

SOURCE = ROOT / "data/diagnostic/authentic/original"

OUTPUT = ROOT / "data/diagnostic_transformed"

PRIVATE = ROOT / "artifacts/feature_analysis"

METRICS = ROOT / "results/metrics/feature_analysis"

EXTENSIONS = {
    ".jpg", ".jpeg", ".png", ".webp"
}


def main():

    print("=" * 65)
    print("VERIVISION AI - TRANSFORMATION INVESTIGATION")
    print("=" * 65)

    images = sorted(
        path for path in SOURCE.rglob("*")
        if path.is_file()
        and path.suffix.lower() in EXTENSIONS
    )

    if not images:

        raise RuntimeError(
            "No original photographs found"
        )

    OUTPUT.mkdir(
        parents=True,
        exist_ok=True
    )

    PRIVATE.mkdir(
        parents=True,
        exist_ok=True
    )

    METRICS.mkdir(
        parents=True,
        exist_ok=True
    )

    predictor = ImagePredictor()

    source_hashes = {
        path: file_hash(path)
        for path in images
    }

    records = []
    errors = []

    print(f"Original photographs: {len(images)}")

    print(
        f"Expected evaluations: "
        f"{len(images) * len(CONDITIONS)}"
    )

    for index, source in enumerate(images, 1):

        image_id = f"IMG_{index:03d}"

        directory = OUTPUT / image_id

        directory.mkdir(
            parents=True,
            exist_ok=True
        )

        reference = predictor.extract_features(
            source
        )

        original = predictor.predict_features(
            reference["fused"]
        )

        original_score = float(
            original["anomaly_score"]
        )

        original_semantic = np.asarray(
            reference["semantic"]
        ).reshape(-1)

        original_forensic = np.asarray(
            reference["forensic"]
        ).reshape(-1)

        for condition in CONDITIONS:

            try:

                if condition == "original":

                    features = reference

                else:

                    transformed = transform_image(
                        source,
                        directory / condition,
                        condition,
                        seed=42 + index
                    )

                    features = (
                        predictor.extract_features(
                            transformed
                        )
                    )

                result = predictor.predict_features(
                    features["fused"]
                )

                score = float(
                    result["anomaly_score"]
                )

                semantic = np.asarray(
                    features["semantic"]
                ).reshape(-1)

                forensic = np.asarray(
                    features["forensic"]
                ).reshape(-1)

                denominator = (
                    np.linalg.norm(
                        original_semantic
                    )
                    * np.linalg.norm(semantic)
                )

                cosine = float(
                    np.dot(
                        original_semantic,
                        semantic
                    ) / max(
                        denominator,
                        1e-12
                    )
                )

                cosine = float(
                    np.clip(cosine, -1, 1)
                )

                forensic_distance = float(
                    np.linalg.norm(
                        forensic - original_forensic
                    )
                )

                records.append({
                    "image_id": image_id,
                    "condition": condition,
                    "original_score": original_score,
                    "anomaly_score": score,
                    "score_change": (
                        score - original_score
                    ),
                    "threshold": predictor.threshold,
                    "predicted_label": int(
                        score > predictor.threshold
                    ),
                    "original_predicted_label": int(
                        original_score
                        > predictor.threshold
                    ),
                    "semantic_cosine_similarity": cosine,
                    "forensic_raw_l2_distance": (
                        forensic_distance
                    )
                })

                print(
                    f"{image_id} | "
                    f"{condition:16s} | "
                    f"Score: {score:.6f} | "
                    f"Change: "
                    f"{score-original_score:+.6f}"
                )

            except Exception as error:

                errors.append({
                    "image_id": image_id,
                    "condition": condition,
                    "error": str(error)
                })

                print(
                    f"[ERROR] {image_id} | "
                    f"{condition}: {error}"
                )

    frame = pd.DataFrame(records)

    frame.to_csv(
        PRIVATE / "transformation_predictions.csv",
        index=False
    )

    with open(
        PRIVATE / "transformation_errors.json",
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(errors, file, indent=4)

    # Use only complete paired images for comparisons.

    complete = frame.groupby(
        "image_id"
    )["condition"].nunique()

    complete_ids = complete[
        complete == len(CONDITIONS)
    ].index

    paired = frame[
        frame["image_id"].isin(complete_ids)
    ].copy()

    if paired.empty:

        raise RuntimeError(
            "No complete transformation pairs"
        )

    results = []

    for condition in CONDITIONS:

        subset = paired[
            paired["condition"] == condition
        ]

        flips = (
            (subset["original_predicted_label"] == 0)
            & (subset["predicted_label"] == 1)
        )

        results.append({
            "condition": condition,
            "images": len(subset),
            "authentic_accuracy": float(
                (subset["predicted_label"] == 0)
                .mean()
            ),
            "false_positive_rate": float(
                subset["predicted_label"].mean()
            ),
            "mean_anomaly_score": float(
                subset["anomaly_score"].mean()
            ),
            "mean_score_change": float(
                subset["score_change"].mean()
            ),
            "authentic_to_ai_flips": int(
                flips.sum()
            ),
            "mean_semantic_similarity": float(
                subset[
                    "semantic_cosine_similarity"
                ].mean()
            ),
            "mean_forensic_raw_l2_distance": float(
                subset[
                    "forensic_raw_l2_distance"
                ].mean()
            )
        })

    result_df = pd.DataFrame(results)

    result_df.to_csv(
        METRICS / "transformation_comparison.csv",
        index=False
    )

    unchanged = all(
        file_hash(path) == digest
        for path, digest in source_hashes.items()
    )

    if not unchanged:

        raise RuntimeError(
            "Original photographs were modified"
        )

    summary = {
        "original_images": len(images),
        "conditions": CONDITIONS,
        "expected_evaluations": (
            len(images) * len(CONDITIONS)
        ),
        "successful_evaluations": len(frame),
        "failed_evaluations": len(errors),
        "complete_paired_images": len(complete_ids),
        "original_images_unchanged": unchanged,
        "model_retrained": False,
        "threshold_modified": False,
        "results": results
    }

    with open(
        METRICS / "transformation_summary.json",
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(summary, file, indent=4)

    print("\nTRANSFORMATION COMPARISON")

    print(
        result_df.to_string(
            index=False
        )
    )

    print(
        f"\nSuccessful evaluations: {len(frame)}"
    )

    print(f"Failed evaluations: {len(errors)}")

    print(
        f"Complete paired images: {len(complete_ids)}"
    )

    print(
        f"Original images unchanged: {unchanged}"
    )

    print("TRANSFORMATION INVESTIGATION COMPLETED")


if __name__ == "__main__":
    main()
