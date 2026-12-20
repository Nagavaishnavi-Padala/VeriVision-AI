import json
import tempfile
import time
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from PIL import Image, ImageOps
from tqdm import tqdm

from src.models.image_predictor import (
    ImagePredictor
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


def main():

    start_time = time.time()

    print("=" * 60)
    print("VERIVISION AI - CONTROLLED JPEG EVALUATION")
    print("=" * 60)

    manifest = pd.read_csv(
        ROOT / "data/splits/clean_test.csv"
    )

    predictor = ImagePredictor()

    output = ROOT / config["results_directory"]

    quality = config["controlled_jpeg_quality"]

    batch_size = config["batch_size"]

    temporary_root = ROOT / "data/processed"

    temporary_root.mkdir(
        parents=True,
        exist_ok=True
    )

    scores = []

    print("Test images:", len(manifest))
    print("JPEG quality:", quality)

    with tempfile.TemporaryDirectory(
        dir=temporary_root
    ) as temp:

        temp = Path(temp)

        with tqdm(
            total=len(manifest),
            unit="image"
        ) as progress:

            for start in range(
                0,
                len(manifest),
                batch_size
            ):

                batch = manifest.iloc[
                    start:start + batch_size
                ]

                converted_paths = []

                for index, record in batch.iterrows():

                    original = (
                        ROOT / record["image_path"]
                    )

                    destination = (
                        temp / f"{index}.jpg"
                    )

                    with Image.open(original) as image:

                        rgb = ImageOps.exif_transpose(
                            image
                        ).convert("RGB")

                        rgb.save(
                            destination,
                            format="JPEG",
                            quality=quality,
                            subsampling=0
                        )

                    converted_paths.append(
                        destination
                    )

                semantic = (
                    predictor.semantic_extractor
                    .extract_batch(converted_paths)
                )

                forensic = np.stack([
                    predictor.forensic_extractor
                    .extract_single(path)
                    for path in converted_paths
                ])

                fused = predictor.fusion.transform(
                    semantic,
                    forensic
                )

                batch_scores = (
                    predictor.detector.anomaly_scores(
                        fused
                    )
                )

                scores.extend(
                    batch_scores.tolist()
                )

                for path in converted_paths:

                    path.unlink()

                progress.update(len(batch))

    scores = np.asarray(scores)

    predictions = (
        scores > predictor.threshold
    ).astype(int)

    labels = manifest["label"].to_numpy()

    metrics = calculate_metrics(
        labels,
        predictions,
        scores
    )

    metrics["jpeg_quality"] = quality

    metrics["jpeg_subsampling"] = 0

    metrics["threshold"] = predictor.threshold

    metrics["model_retrained"] = False

    metrics["execution_time_seconds"] = round(
        time.time() - start_time,
        2
    )

    table = manifest.copy()

    table["anomaly_score"] = scores

    table["prediction"] = predictions

    table.to_csv(
        output / "controlled_jpeg_predictions.csv",
        index=False
    )

    with open(
        output / "controlled_jpeg_summary.json",
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            metrics,
            file,
            indent=4
        )

    print("\nCONTROLLED JPEG RESULTS")
    print("-" * 60)

    print(
        "Accuracy:",
        f"{metrics['accuracy'] * 100:.2f}%"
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

    print(
        "Execution time:",
        metrics["execution_time_seconds"],
        "seconds"
    )

    print("=" * 60)
    print("CONTROLLED JPEG EVALUATION SUCCESSFUL")
    print("=" * 60)


if __name__ == "__main__":

    main()