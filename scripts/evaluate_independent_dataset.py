
import argparse
import json
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from tqdm import tqdm

from src.models.image_predictor import (
    ImagePredictor,
    file_hash
)

from scripts.recover_detection_sensitivity import (
    protected_hashes,
    candidate_scores
)

from scripts.investigate_features import (
    calculate_metrics
)


ROOT = Path(__file__).resolve().parents[1]

DATA = ROOT / "data/evaluation_v2"

PRIVATE = ROOT / "artifacts/independent_validation_v2"

METRICS = ROOT / "results/metrics/independent_validation_v2"

FROZEN = (
    ROOT
    / "results/metrics/recovery_v2/frozen_candidate.json"
)


def read_json(path):

    with open(path, encoding="utf-8") as file:

        return json.load(file)


def require(condition, message):

    if not condition:

        raise RuntimeError(message)


def load_manifest():

    audit = read_json(
        PRIVATE / "audit_summary.json"
    )

    require(
        audit["audit_passed"],
        "Dataset audit did not pass"
    )

    require(
        audit["duplicate_issues"] == 0,
        "Unresolved duplicate issues"
    )

    manifest = pd.read_csv(
        PRIVATE / "independent_manifest.csv"
    )

    require(
        len(manifest) == audit["total_images"],
        "Manifest count mismatch"
    )

    require(
        manifest["image_path"].is_unique,
        "Duplicate manifest paths"
    )

    require(
        set(manifest["label"]) == {0, 1},
        "Both image classes are required"
    )

    require(
        set(manifest["condition"])
        == {"original", "whatsapp"},
        "Invalid image conditions"
    )

    for parent, group in manifest.groupby("parent_id"):

        require(
            len(group) == 2,
            f"Incomplete pair: {parent}"
        )

        require(
            group["label"].nunique() == 1,
            f"Inconsistent pair labels: {parent}"
        )

        require(
            set(group["condition"])
            == {"original", "whatsapp"},
            f"Invalid pair: {parent}"
        )

    expected = set()

    for row in manifest.itertuples():

        path = (ROOT / row.image_path).resolve()

        require(
            path.is_relative_to(DATA.resolve()),
            "Image outside independent dataset"
        )

        require(
            path.is_file(),
            f"Missing image: {path}"
        )

        require(
            file_hash(path) == row.sha256,
            f"Image changed after audit: {path}"
        )

        expected.add(path)

    actual = {
        path.resolve()
        for path in DATA.rglob("*")
        if path.is_file()
        and path.suffix.lower()
        in {".jpg", ".jpeg", ".png", ".webp"}
    }

    require(
        actual == expected,
        "Dataset changed. Repeat the dataset audit."
    )

    for condition in ["original", "whatsapp"]:

        group = manifest.loc[
            manifest["condition"].eq(condition)
        ]

        for label in [0, 1]:

            require(
                group["label"].eq(label).sum() >= 4,
                "Insufficient independent images"
            )

    return manifest


def load_frozen_models():

    selection = read_json(FROZEN)

    require(
        selection["status"]
        == "frozen_for_independent_validation",
        "Invalid frozen candidate status"
    )

    require(
        protected_hashes()
        == selection["baseline_checksums"],
        "Protected model artifacts changed"
    )

    for name, digest in selection[
        "source_checksums"
    ].items():

        require(
            file_hash(ROOT / name) == digest,
            f"Source code changed: {name}"
        )

    models = {}

    for role, candidate in selection[
        "candidates"
    ].items():

        path = ROOT / candidate["artifact"]

        require(
            file_hash(path) == candidate["sha256"],
            f"Frozen model changed: {role}"
        )

        model = joblib.load(path)

        threshold = candidate["threshold"]

        require(
            np.isclose(
                threshold,
                model["thresholds"][
                    candidate["calibration"]
                ],
                rtol=0,
                atol=1e-12
            ),
            "Frozen threshold mismatch"
        )

        models[role] = {
            "name": candidate["model"],
            "detector": model,
            "threshold": float(threshold)
        }

    return selection, models


def wilson_interval(successes, total):

    if total == 0:

        return None, None

    z = 1.959964

    p = successes / total

    denominator = 1 + z**2 / total

    center = (
        p + z**2 / (2 * total)
    ) / denominator

    margin = (
        z * np.sqrt(
            p * (1 - p) / total
            + z**2 / (4 * total**2)
        )
    ) / denominator

    return (
        float(max(0, center - margin)),
        float(min(1, center + margin))
    )


def paired_analysis(predictions):

    records = []

    for name, group in predictions.groupby("model"):

        original = group.loc[
            group["condition"].eq("original")
        ].set_index("parent_id")

        whatsapp = group.loc[
            group["condition"].eq("whatsapp")
        ].set_index("parent_id")

        whatsapp = whatsapp.reindex(original.index)

        require(
            not whatsapp["prediction"].isna().any(),
            "Incomplete prediction pairs"
        )

        require(
            original["actual_label"].equals(
                whatsapp["actual_label"]
            ),
            "Prediction pair labels differ"
        )

        for label in [0, 1]:

            mask = original["actual_label"].eq(label)

            first = original.loc[mask]

            second = whatsapp.loc[mask]

            first_correct = (
                first["prediction"]
                == first["actual_label"]
            )

            second_correct = (
                second["prediction"]
                == second["actual_label"]
            )

            records.append({
                "model": name,
                "category": (
                    "authentic" if label == 0
                    else "synthetic"
                ),
                "pairs": len(first),
                "both_correct": int(
                    (first_correct & second_correct).sum()
                ),
                "both_incorrect": int(
                    (~first_correct & ~second_correct).sum()
                ),
                "correct_to_incorrect": int(
                    (first_correct & ~second_correct).sum()
                ),
                "incorrect_to_correct": int(
                    (~first_correct & second_correct).sum()
                ),
                "prediction_flip_rate": float(
                    first["prediction"]
                    .ne(second["prediction"])
                    .mean()
                ),
                "mean_score_change": float(
                    (
                        second["score"]
                        - first["score"]
                    ).mean()
                )
            })

    return pd.DataFrame(records)


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--confirm-pairs",
        action="store_true",
        help="Confirm that image pairs were visually reviewed."
    )

    args = parser.parse_args()

    require(
        args.confirm_pairs,
        "Review the original and WhatsApp pairs first."
    )

    start = time.perf_counter()

    print("=" * 65)

    print("VERIVISION AI - INDEPENDENT VALIDATION")

    print("=" * 65)

    METRICS.mkdir(
        parents=True,
        exist_ok=True
    )

    manifest = load_manifest()

    selection, models = load_frozen_models()

    before = protected_hashes()

    predictor = ImagePredictor()

    semantic_vectors = []

    forensic_vectors = []

    baseline_scores = []

    print("\nExtracting independent image features...")

    for row in tqdm(
        manifest.itertuples(),
        total=len(manifest)
    ):

        path = ROOT / row.image_path

        features = predictor.extract_features(path)

        semantic_vectors.append(
            np.asarray(
                features["semantic"]
            ).reshape(1, -1)
        )

        forensic_vectors.append(
            np.asarray(
                features["forensic"]
            ).reshape(1, -1)
        )

        result = predictor.predict_features(
            features["fused"]
        )

        baseline_scores.append(
            result["anomaly_score"]
        )

    semantic = np.vstack(semantic_vectors)

    forensic = np.vstack(forensic_vectors)

    require(
        semantic.shape == (len(manifest), 384),
        "Invalid semantic feature shape"
    )

    require(
        forensic.shape == (len(manifest), 72),
        "Invalid forensic feature shape"
    )

    require(
        np.isfinite(semantic).all()
        and np.isfinite(forensic).all(),
        "Invalid extracted features"
    )

    np.save(
        PRIVATE / "semantic_features.npy",
        semantic
    )

    np.save(
        PRIVATE / "forensic_features.npy",
        forensic
    )

    outputs = [{
        "model": "original_fusion",
        "scores": np.asarray(baseline_scores),
        "threshold": float(predictor.threshold),
        "dimensions": 284
    }]

    for candidate in models.values():

        detector = candidate["detector"]

        scores = candidate_scores(
            detector,
            semantic,
            forensic
        )

        outputs.append({
            "model": candidate["name"],
            "scores": scores,
            "threshold": candidate["threshold"],
            "dimensions": detector["dimensions"]
        })

    metric_rows = []

    category_rows = []

    predictions = []

    for output in outputs:

        scores = output["scores"]

        threshold = output["threshold"]

        name = output["model"]

        require(
            np.isfinite(scores).all(),
            "Invalid anomaly scores"
        )

        frame = manifest[[
            "parent_id",
            "category",
            "generator",
            "label",
            "condition"
        ]].copy()

        frame = frame.rename(
            columns={"label": "actual_label"}
        )

        frame["model"] = name

        frame["score"] = scores

        frame["threshold"] = threshold

        frame["prediction"] = (
            scores > threshold
        ).astype(int)

        predictions.append(frame)

        for condition in [
            "original",
            "whatsapp"
        ]:

            group = frame.loc[
                frame["condition"].eq(condition)
            ]

            row = calculate_metrics(
                name,
                group["actual_label"],
                group["score"],
                threshold,
                output["dimensions"]
            )

            row["condition"] = condition

            recall_ci = wilson_interval(
                row["true_positives"],
                row["true_positives"]
                + row["false_negatives"]
            )

            fpr_ci = wilson_interval(
                row["false_positives"],
                row["false_positives"]
                + row["true_negatives"]
            )

            row["recall_ci_lower"] = recall_ci[0]

            row["recall_ci_upper"] = recall_ci[1]

            row["fpr_ci_lower"] = fpr_ci[0]

            row["fpr_ci_upper"] = fpr_ci[1]

            metric_rows.append(row)

            for generator, subset in group.groupby(
                "generator"
            ):

                correct = (
                    subset["prediction"]
                    == subset["actual_label"]
                ).sum()

                category_rows.append({
                    "model": name,
                    "condition": condition,
                    "generator": generator,
                    "images": len(subset),
                    "correct_predictions": int(correct),
                    "accuracy": float(
                        correct / len(subset)
                    )
                })

        print(f"[PASS] Evaluated {name}")

    comparison = pd.DataFrame(metric_rows)

    all_predictions = pd.concat(
        predictions,
        ignore_index=True
    )

    paired = paired_analysis(all_predictions)

    require(
        protected_hashes() == before,
        "Protected model artifacts changed"
    )

    require(
        file_hash(FROZEN) == frozen_hash,
        "Frozen selection changed"
    )

    for candidate in selection[
        "candidates"
    ].values():

        require(
            file_hash(
                ROOT / candidate["artifact"]
            ) == candidate["sha256"],
            "Recovery model artifact changed"
        )

    comparison.to_csv(
        METRICS / "independent_comparison.csv",
        index=False
    )

    paired.to_csv(
        METRICS / "paired_comparison.csv",
        index=False
    )

    pd.DataFrame(category_rows).to_csv(
        METRICS / "generator_comparison.csv",
        index=False
    )

    all_predictions.to_csv(
        PRIVATE / "independent_predictions.csv",
        index=False
    )

    summary = {
        "module": "21 Part 3",
        "total_images": len(manifest),
        "independent_parents": int(
            manifest["parent_id"].nunique()
        ),
        "models_evaluated": len(outputs),
        "evaluation_rows": len(comparison),
        "primary_candidate": selection[
            "primary_candidate"
        ],
        "model_retrained": False,
        "threshold_retuned": False,
        "frozen_selection_sha256": frozen_hash,
        "manifest_sha256": file_hash(
            PRIVATE / "independent_manifest.csv"
        ),
        "protected_artifacts_unchanged": True,
        "approved_for_deployment": False,
        "execution_time_seconds": round(
            time.perf_counter() - start,
            2
        )
    }

    with open(
        METRICS / "independent_summary.json",
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(summary, file, indent=4)

    print("\nINDEPENDENT EVALUATION RESULTS")

    print(
        comparison[[
            "model",
            "condition",
            "accuracy",
            "balanced_accuracy",
            "recall",
            "false_positive_rate",
            "roc_auc"
        ]].to_string(index=False)
    )

    print("\nPAIRED WHATSAPP ANALYSIS")

    print(paired.to_string(index=False))

    print("\n[PASS] Frozen models preserved")

    print("INDEPENDENT VALIDATION COMPLETED")


if __name__ == "__main__":

    frozen_hash = file_hash(FROZEN)

    main()
