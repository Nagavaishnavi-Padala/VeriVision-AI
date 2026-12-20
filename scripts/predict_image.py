import argparse
import json
from pathlib import Path

import pandas as pd

from src.models.image_predictor import (
    ImagePredictor
)


ROOT = Path(__file__).resolve().parents[1]


def main():

    parser = argparse.ArgumentParser(
        description="VeriVision AI image detection"
    )

    group = parser.add_mutually_exclusive_group(
        required=True
    )

    group.add_argument(
        "--image",
        type=str,
        help="Path to input image"
    )

    group.add_argument(
        "--validation-sample",
        action="store_true",
        help="Predict the first authentic validation image"
    )

    parser.add_argument(
        "--device",
        choices=["auto", "cpu", "cuda"],
        default="auto"
    )

    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help="Optional JSON output path"
    )

    args = parser.parse_args()

    print("=" * 60)
    print("VERIVISION AI - IMAGE PREDICTION")
    print("=" * 60)

    if args.validation_sample:

        manifest = pd.read_csv(
            ROOT / "data/splits/clean_validation.csv"
        )

        sample = manifest.iloc[0]

        image_path = ROOT / sample["image_path"]

        source = "validation_smoke_test"

    else:

        image_path = Path(args.image).resolve()

        source = "user_image"

    try:

        predictor = ImagePredictor(
            device=args.device
        )

        print("\nAnalyzing:", image_path.name)

        result = predictor.predict_image(
            image_path
        )

    except (
        FileNotFoundError,
        ValueError,
        RuntimeError,
        OSError
    ) as error:

        parser.exit(
            1,
            f"\nPREDICTION FAILED: {error}\n"
        )

    result["source"] = source

    print("\nPREDICTION RESULT")
    print("-" * 60)

    print(
        "Image:",
        result["image_name"]
    )

    print(
        "Format:",
        result["format"]
    )

    print(
        "Resolution:",
        f"{result['width']} x {result['height']}"
    )

    print(
        "Prediction:",
        result["label"]
    )

    print(
        "Anomaly score:",
        f"{result['anomaly_score']:.8f}"
    )

    print(
        "Threshold:",
        f"{result['threshold']:.8f}"
    )

    print(
        "Semantic features:",
        result["semantic_dimensions"]
    )

    print(
        "Forensic features:",
        result["forensic_dimensions"]
    )

    print(
        "Fused features:",
        result["fused_dimensions"]
    )

    print(
        "Processing time:",
        result["processing_time_seconds"],
        "seconds"
    )

    print("\nNote:", result["disclaimer"])

    if args.output:

        output_path = Path(args.output)

        output_path.parent.mkdir(
            parents=True,
            exist_ok=True
        )

        with open(
            output_path,
            "w",
            encoding="utf-8"
        ) as file:

            json.dump(
                result,
                file,
                indent=4
            )

        print("\nResult saved:", output_path)

    print("=" * 60)
    print("IMAGE PREDICTION SUCCESSFUL")
    print("=" * 60)


if __name__ == "__main__":

    main()