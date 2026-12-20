import hashlib
import json
import tempfile
import time

from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from tqdm import tqdm

from src.models.image_predictor import ImagePredictor

from src.preprocessing.robustness_transforms import (
    transform_image
)

from src.utils.evaluation_metrics import (
    calculate_metrics
)


ROOT = Path(__file__).resolve().parents[1]

CONFIG = yaml.safe_load(
    (ROOT / "configs/robustness.yaml").read_text(
        encoding="utf-8"
    )
)


def checksum(path):

    return hashlib.sha256(
        Path(path).read_bytes()
    ).hexdigest()


def extract_score(predictor, path):

    result = predictor.predict_image(path)

    if isinstance(result, dict):

        return float(
            result["anomaly_score"]
        )

    return float(result.anomaly_score)


def verify_artifacts():

    summary = json.loads(
        (
            ROOT /
            CONFIG["paths"]["anomaly_summary"]
        ).read_text(encoding="utf-8")
    )

    assert checksum(
        ROOT / CONFIG["paths"]["model"]
    ) == summary["model_sha256"]

    assert checksum(
        ROOT / CONFIG["paths"]["fusion"]
    ) == summary["fusion_pipeline_sha256"]

    return float(summary["threshold"])


def main():

    start = time.time()

    print("=" * 60)
    print("VERIVISION AI - CROSS-DATASET EVALUATION")
    print("=" * 60)

    threshold = verify_artifacts()

    print("[PASS] Model artifact integrity")

    manifest = pd.read_csv(
        ROOT /
        CONFIG["external_dataset"]["manifest"]
    )

    assert manifest["sha256"].is_unique
    assert len(manifest) == 700

    original = pd.read_csv(
        ROOT /
        CONFIG["paths"]["clean_manifest"]
    )

    assert set(
        manifest["sha256"]
    ).isdisjoint(original["sha256"])

    print("[PASS] External dataset independence")

    predictor = ImagePredictor()

    results_dir = ROOT / CONFIG["paths"]["results"]

    work_dir = ROOT / "data/processed"

    work_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    records = []

    with tempfile.TemporaryDirectory(
        dir=work_dir
    ) as temp:

        for condition in [
            "original",
            "jpeg_95"
        ]:

            print(f"\nCondition: {condition}")

            for row in tqdm(
                manifest.itertuples(index=False),
                total=len(manifest)
            ):

                source = ROOT / row.image_path

                transformed = transform_image(
                    source,
                    Path(temp) / "image",
                    condition,
                )

                score = extract_score(
                    predictor,
                    transformed
                )

                records.append({
                    "image_path": row.image_path,
                    "generator": row.generator,
                    "label": int(row.label),
                    "condition": condition,
                    "anomaly_score": score,
                    "threshold": threshold,
                    "prediction": int(
                        score > threshold
                    ),
                })

    predictions = pd.DataFrame(records)

    predictions.to_csv(
        results_dir / "external_predictions.csv",
        index=False
    )

    summaries = []

    for condition, group in predictions.groupby(
        "condition"
    ):

        metrics = calculate_metrics(
            group["label"].to_numpy(),
            group["prediction"].to_numpy(),
            group["anomaly_score"].to_numpy()
        )

        metrics["condition"] = condition

        summaries.append(metrics)

    comparison = pd.DataFrame(summaries)

    comparison.to_csv(
        results_dir / "external_comparison.csv",
        index=False
    )

    generator_results = (
        predictions[
            predictions["label"] == 1
        ]
        .groupby(
            ["condition", "generator"]
        )["prediction"]
        .agg(
            total="size",
            detected="sum",
            detection_rate="mean"
        )
        .reset_index()
    )

    generator_results.to_csv(
        results_dir / "external_generator_results.csv",
        index=False
    )

    verify_artifacts()

    summary = {
        "dataset": "Tiny-GenImage",
        "total_images": len(manifest),
        "threshold": threshold,
        "model_retrained": False,
        "threshold_retuned": False,
        "conditions": summaries,
        "execution_time_seconds": round(
            time.time() - start,
            2
        ),
    }

    (
        results_dir /
        "external_evaluation_summary.json"
    ).write_text(
        json.dumps(
            summary,
            indent=4,
            default=lambda value: value.item()
        ),
        encoding="utf-8"
    )

    print("\nCROSS-DATASET RESULTS")

    print(
        comparison[
            [
                "condition",
                "accuracy",
                "precision",
                "recall",
                "f1_score",
                "roc_auc",
            ]
        ].to_string(index=False)
    )

    print("\nGENERATOR RESULTS")

    print(
        generator_results.to_string(
            index=False
        )
    )

    print("=" * 60)
    print("CROSS-DATASET EVALUATION SUCCESSFUL")
    print("=" * 60)


if __name__ == "__main__":
    main()