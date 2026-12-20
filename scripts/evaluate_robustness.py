import hashlib
import json
import tempfile
import time

from pathlib import Path

import pandas as pd
import yaml

from tqdm import tqdm

from src.models.image_predictor import ImagePredictor

from src.preprocessing.robustness_transforms import (
    CONDITIONS,
    transform_image,
)

from src.utils.evaluation_metrics import (
    calculate_metrics
)

from scripts.evaluate_external_dataset import (
    extract_score,
    verify_artifacts,
)


ROOT = Path(__file__).resolve().parents[1]

CONFIG = yaml.safe_load(
    (ROOT / "configs/robustness.yaml").read_text(
        encoding="utf-8"
    )
)


def select_samples():

    manifest = pd.read_csv(
        ROOT / "data/splits/clean_test.csv"
    )

    config = CONFIG["robustness"]

    seed = CONFIG["random_seed"]

    authentic = manifest[
        manifest["label"] == 0
    ].sample(
        n=config["authentic_samples"],
        random_state=seed
    )

    synthetic = manifest[
        manifest["label"] == 1
    ]

    groups = []

    for generator, group in synthetic.groupby(
        "generator"
    ):

        groups.append(
            group.sample(
                n=config["samples_per_generator"],
                random_state=seed
            )
        )

    return pd.concat(
        [authentic] + groups,
        ignore_index=True
    )


def main():

    start = time.time()

    print("=" * 60)
    print("VERIVISION AI - ROBUSTNESS EVALUATION")
    print("=" * 60)

    threshold = verify_artifacts()

    predictor = ImagePredictor()

    manifest = select_samples()

    results_dir = ROOT / CONFIG["paths"]["results"]

    work_dir = ROOT / "data/processed"

    work_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    manifest.to_csv(
        results_dir / "robustness_manifest.csv",
        index=False
    )

    print(f"\nSelected images: {len(manifest)}")
    print(f"Conditions: {len(CONDITIONS)}")
    print(f"Frozen threshold: {threshold:.8f}")

    records = []

    with tempfile.TemporaryDirectory(
        dir=work_dir
    ) as temp:

        for condition in CONDITIONS:

            print(f"\nEvaluating: {condition}")

            for row in tqdm(
                manifest.itertuples(index=False),
                total=len(manifest)
            ):

                source = ROOT / row.image_path

                seed = int(
                    hashlib.sha256(
                        row.sha256.encode()
                    ).hexdigest()[:8],
                    16
                )

                transformed = transform_image(
                    source,
                    Path(temp) / "image",
                    condition,
                    seed=seed,
                )

                score = extract_score(
                    predictor,
                    transformed
                )

                records.append({
                    "image_path": row.image_path,
                    "sha256": row.sha256,
                    "generator": row.generator,
                    "label": int(row.label),
                    "condition": condition,
                    "threshold": threshold,
                    "anomaly_score": score,
                    "prediction": int(
                        score > threshold
                    ),
                })

            pd.DataFrame(records).to_csv(
                results_dir /
                "robustness_predictions.csv",
                index=False
            )

    predictions = pd.DataFrame(records)

    summaries = []

    for condition in CONDITIONS:

        group = predictions[
            predictions["condition"] == condition
        ]

        metrics = calculate_metrics(
            group["label"].to_numpy(),
            group["prediction"].to_numpy(),
            group["anomaly_score"].to_numpy()
        )

        metrics["condition"] = condition

        summaries.append(metrics)

    comparison = pd.DataFrame(summaries)

    original_auc = comparison.loc[
        comparison["condition"] == "original",
        "roc_auc"
    ].iloc[0]

    comparison["auc_change_from_original"] = (
        comparison["roc_auc"] - original_auc
    )

    comparison.to_csv(
        results_dir / "robustness_comparison.csv",
        index=False
    )

    verify_artifacts()

    summary = {
        "images_per_condition": len(manifest),
        "total_predictions": len(predictions),
        "conditions": CONDITIONS,
        "threshold": threshold,
        "model_retrained": False,
        "threshold_retuned": False,
        "execution_time_seconds": round(
            time.time() - start,
            2
        ),
        "results": comparison.to_dict(
            orient="records"
        ),
    }

    (
        results_dir /
        "robustness_summary.json"
    ).write_text(
        json.dumps(
            summary,
            indent=4,
            default=lambda value: value.item()
        ),
        encoding="utf-8"
    )

    print("\nROBUSTNESS RESULTS")

    print(
        comparison[
            [
                "condition",
                "accuracy",
                "recall",
                "roc_auc",
                "false_positive_rate",
            ]
        ].to_string(index=False)
    )

    print("=" * 60)
    print("ROBUSTNESS EVALUATION SUCCESSFUL")
    print("=" * 60)


if __name__ == "__main__":
    main()