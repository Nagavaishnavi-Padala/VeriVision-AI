import argparse
import json

from pathlib import Path

import pandas as pd
import yaml

from src.models.image_predictor import (
    ImagePredictor
)

from src.explainability.image_explainer import (
    ImageExplainer
)

from src.explainability.feature_analysis import (
    analyze_cached_features
)


ROOT = Path(__file__).resolve().parents[1]

CONFIG = yaml.safe_load(
    (
        ROOT /
        "configs/explainability.yaml"
    ).read_text(
        encoding="utf-8"
    )
)


def main():

    parser = argparse.ArgumentParser(
        description="VeriVision AI Image Explanation"
    )

    group = parser.add_mutually_exclusive_group(
        required=True
    )

    group.add_argument(
        "--image",
        type=Path
    )

    group.add_argument(
        "--validation-sample",
        action="store_true"
    )

    group.add_argument(
        "--synthetic-sample",
        action="store_true"
    )

    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None
    )

    args = parser.parse_args()

    sample_type = None

    if args.validation_sample:

        manifest = pd.read_csv(
            ROOT /
            CONFIG["paths"][
                "validation_manifest"
            ]
        )

        row = manifest[
            manifest["label"] == 0
        ].sort_values(
            "image_path"
        ).iloc[0]

        image_path = ROOT / row["image_path"]

        sample_type = "authentic"

    elif args.synthetic_sample:

        manifest = pd.read_csv(
            ROOT /
            CONFIG["paths"][
                "test_manifest"
            ]
        )

        row = manifest[
            manifest["label"] == 1
        ].sort_values(
            "image_path"
        ).iloc[0]

        image_path = ROOT / row["image_path"]

        sample_type = "synthetic"

    else:

        image_path = args.image

    image_path = image_path.resolve()

    output_dir = (
        args.output_dir
        or ROOT /
        CONFIG["paths"]["output_directory"] /
        (sample_type or image_path.stem)
    )

    print("=" * 60)
    print("VERIVISION AI - EXPLAINABLE AI")
    print("=" * 60)

    print(f"Image: {image_path.name}")

    print("\nLoading frozen model...")

    predictor = ImagePredictor()

    explainer = ImageExplainer(
        predictor,
        CONFIG,
        ROOT / "data/processed"
    )

    print("\nAnalyzing feature groups...")

    analysis = analyze_cached_features(
        predictor,
        image_path,
        ROOT,
        CONFIG
    )

    if analysis is not None:

        print(
            "[PASS] Cached feature group analysis"
        )

    else:

        print(
            "[INFO] Cached feature vectors "
            "not available for this image"
        )

    print("\nGenerating forensic visualizations...")

    report = explainer.explain(
        image_path,
        output_dir,
        feature_analysis=analysis
    )

    if sample_type is not None:

        report["ground_truth_label"] = (
            0 if sample_type == "authentic"
            else 1
        )

        metrics_dir = (
            ROOT /
            CONFIG["paths"]["metrics_directory"]
        )

        metrics_dir.mkdir(
            parents=True,
            exist_ok=True
        )

        (
            metrics_dir /
            f"{sample_type}_explanation.json"
        ).write_text(
            json.dumps(
                report,
                indent=4
            ),
            encoding="utf-8"
        )

    print("\nEXPLANATION SUMMARY")

    print("-" * 60)

    print(
        f"Prediction: "
        f"{report['prediction']}"
    )

    print(
        f"Anomaly score: "
        f"{report['anomaly_score']:.8f}"
    )

    print(
        f"Threshold: "
        f"{report['threshold']:.8f}"
    )

    print(
        f"Regions analyzed: "
        f"{len(report['regions'])}"
    )

    print(
        f"Processing time: "
        f"{report['processing_time_seconds']} seconds"
    )

    print(f"Output directory: {output_dir}")

    print("=" * 60)
    print("IMAGE EXPLANATION SUCCESSFUL")
    print("=" * 60)


if __name__ == "__main__":
    main()