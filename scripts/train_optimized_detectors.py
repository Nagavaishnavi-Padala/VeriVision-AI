import json
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import yaml

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

from src.models.optimized_detector import (
    OptimizedDetector
)

from scripts.extend_authentic_dataset import (
    file_hash,
    model_snapshot
)


ROOT = Path(__file__).resolve().parents[1]

CACHE = ROOT / "features_cache/optimization_v2"

ARTIFACTS = ROOT / "artifacts/optimization_v2"

METRICS = ROOT / "results/metrics/optimized_models"

FIGURES = ROOT / "results/figures/optimized_models"

CONFIG_PATH = ROOT / "configs/optimized_anomaly.yaml"


def load_config():

    with open(
        CONFIG_PATH,
        encoding="utf-8"
    ) as file:

        return yaml.safe_load(file)["optimization"]


def load_split(split, config):

    manifest = pd.read_csv(
        CACHE / f"{split}_manifest.csv"
    )

    semantic = np.load(
        CACHE / f"semantic_{split}.npy"
    )

    forensic = np.load(
        CACHE / f"forensic_{split}.npy"
    )

    if set(manifest["label"]) != {0}:

        raise RuntimeError("Non-authentic image detected")

    if set(manifest["split"]) != {split}:

        raise RuntimeError("Incorrect dataset split")

    if semantic.shape != (
        len(manifest),
        config["semantic_dimensions"]
    ):

        raise RuntimeError("Semantic dimension mismatch")

    if forensic.shape != (
        len(manifest),
        config["forensic_dimensions"]
    ):

        raise RuntimeError("Forensic dimension mismatch")

    features = np.concatenate(
        [semantic, forensic],
        axis=1
    )

    if not np.isfinite(features).all():

        raise RuntimeError("Invalid feature values")

    return manifest, features


def validation_roles(manifest, config):

    rng = np.random.default_rng(
        config["random_seed"]
    )

    originals = manifest[
        manifest["augmentation"] == "original"
    ]

    if not originals["parent_id"].is_unique:

        raise RuntimeError("Duplicate validation parents")

    calibration = set()
    audit = set()

    for _, group in originals.groupby("source"):

        parents = np.array(
            sorted(group["parent_id"].astype(str))
        )

        rng.shuffle(parents)

        count = round(

            len(parents) *

            config["calibration_parent_fraction"]
        )

        if not 0 < count < len(parents):

            raise RuntimeError(
                "Insufficient validation parent groups"
            )

        calibration.update(parents[:count])

        audit.update(parents[count:])

    if not calibration.isdisjoint(audit):

        raise RuntimeError("Validation parent leakage")

    roles = manifest["parent_id"].map(

        lambda parent:

        "calibration"

        if parent in calibration

        else "audit"

        if parent in audit

        else "unknown"
    )

    if "unknown" in set(roles):

        raise RuntimeError("Unassigned validation parent")

    return roles.to_numpy()


def calculate_stability(
    manifest,
    features,
    config
):

    originals = manifest[
        manifest["augmentation"] == "original"
    ]

    augmented = manifest[
        manifest["augmentation"] != "original"
    ]

    parent_lookup = dict(
        zip(
            originals["parent_id"],
            originals.index
        )
    )

    reference_indices = np.array([

        parent_lookup[parent]

        for parent in augmented["parent_id"]
    ])

    scale = features[
        originals.index
    ].astype(np.float64).std(axis=0)

    active = scale > 1e-8

    safe_scale = np.where(
        active,
        scale,
        1.0
    )

    drift = np.abs(

        features[
            augmented.index
        ].astype(np.float64)

        - features[
            reference_indices
        ].astype(np.float64)

    ) / safe_scale

    feature_drift = np.median(
        drift,
        axis=0
    )

    semantic_dim = config["semantic_dimensions"]

    semantic_active = active[:semantic_dim]

    forensic_active = active[semantic_dim:]

    if (
        not semantic_active.any()
        or not forensic_active.any()
    ):

        raise RuntimeError("Missing active feature group")

    semantic_drift = float(

        np.median(

            drift[:, :semantic_dim][
                :, semantic_active
            ].mean(axis=1)
        )
    )

    forensic_drift = float(

        np.median(

            drift[:, semantic_dim:][
                :, forensic_active
            ].mean(axis=1)
        )
    )

    floor = config["stability_floor"]

    reliability = 1 / (

        np.array([
            semantic_drift,
            forensic_drift
        ]) + floor
    )

    shares = reliability / reliability.sum()

    # Keep both feature groups represented.
    # This restriction is set before test evaluation.

    semantic_share = float(
        np.clip(shares[0], 0.5, 0.9)
    )

    return {

        "active": active,

        "feature_drift": feature_drift,

        "semantic_drift": semantic_drift,

        "forensic_drift": forensic_drift,

        "semantic_share": semantic_share,

        "forensic_share": 1 - semantic_share
    }


def build_weights(name, config, stability):

    semantic_dim = config["semantic_dimensions"]

    size = len(stability["active"])

    weights = np.zeros(
        size,
        dtype=np.float64
    )

    adaptive = (
        config["candidates"][name] == "adaptive"
    )

    if adaptive:

        shares = [

            stability["semantic_share"],

            stability["forensic_share"]
        ]

    else:

        shares = config["candidates"][name]

    ranges = [

        slice(0, semantic_dim),

        slice(semantic_dim, size)
    ]

    for share, group_slice in zip(
        shares,
        ranges
    ):

        active = stability["active"][group_slice]

        if share == 0:
            continue

        if adaptive:

            raw = np.sqrt(

                1 / (

                    config["stability_floor"]

                    + stability[
                        "feature_drift"
                    ][group_slice]
                )
            )

        else:

            raw = np.ones(
                len(active),
                dtype=np.float64
            )

        raw[~active] = 0

        # Squared weights sum to the group share.

        weights[group_slice] = (

            np.sqrt(share)

            * raw / np.linalg.norm(raw)
        )

    return weights


def image_fpr(scores, threshold):

    return float(
        np.mean(scores > threshold)
    )


def parent_fpr(scores, parents, threshold):

    maxima = pd.DataFrame({

        "parent_id": parents,

        "score": scores

    }).groupby("parent_id")["score"].max()

    return float(
        np.mean(maxima > threshold)
    )


def main():

    started = time.perf_counter()

    config = load_config()

    for directory in [

        ARTIFACTS,
        METRICS,
        FIGURES

    ]:

        directory.mkdir(
            parents=True,
            exist_ok=True
        )

    old_models = model_snapshot()

    with open(
        ROOT /
        "results/metrics/optimized_features/"
        "optimized_features_summary.json",
        encoding="utf-8"
    ) as file:

        feature_summary = json.load(file)

    if old_models != feature_summary["model_checksums"]:

        raise RuntimeError("Original model changed")

    train_manifest, train = load_split(
        "train", config
    )

    val_manifest, validation = load_split(
        "validation", config
    )

    if not set(
        train_manifest["parent_id"]
    ).isdisjoint(
        set(val_manifest["parent_id"])
    ):

        raise RuntimeError("Training parent leakage")

    if not set(
        train_manifest["sha256"]
    ).isdisjoint(
        set(val_manifest["sha256"])
    ):

        raise RuntimeError("Training image leakage")

    full_manifest = pd.read_csv(
        CACHE / "feature_manifest.csv"
    )

    for split, split_manifest in [

        ("train", train_manifest),

        ("validation", val_manifest)
    ]:

        expected = full_manifest[
            full_manifest["split"] == split
        ].reset_index(drop=True)

        if not expected["sha256"].equals(
            split_manifest["sha256"]
        ):

            raise RuntimeError("Feature manifest mismatch")

    roles = validation_roles(
        val_manifest,
        config
    )

    cal_mask = roles == "calibration"
    audit_mask = roles == "audit"

    cal_parents = val_manifest.loc[
        cal_mask,
        "parent_id"
    ].to_numpy()

    audit_parents = val_manifest.loc[
        audit_mask,
        "parent_id"
    ].to_numpy()

    stability = calculate_stability(
        train_manifest,
        train,
        config
    )

    print("=" * 65)
    print("VERIVISION AI - OPTIMIZED MODEL TRAINING")
    print("=" * 65)

    print("Training images:", len(train))

    print("Calibration images:", int(cal_mask.sum()))

    print("Audit images:", int(audit_mask.sum()))

    print("Calibration parents:", len(set(cal_parents)))

    print("Audit parents:", len(set(audit_parents)))

    print(
        "Adaptive semantic share:",
        stability["semantic_share"]
    )

    print(
        "Adaptive forensic share:",
        stability["forensic_share"]
    )

    comparison = []

    score_records = []

    subgroup_records = []

    weight_records = []

    model_hashes = {}

    semantic_dim = config["semantic_dimensions"]

    for name in config["candidates"]:

        print("\nTraining:", name)

        weights = build_weights(

            name,
            config,
            stability
        )

        model = OptimizedDetector(
            weights,
            config
        ).fit(train)

        calibration_scores = model.anomaly_scores(

            validation[cal_mask]
        )

        model.calibrate(
            calibration_scores,
            cal_parents
        )

        audit_scores = model.anomaly_scores(

            validation[audit_mask]
        )

        report = {

            "model": name,

            "semantic_share": float(
                np.sum(weights[:semantic_dim] ** 2)
            ),

            "forensic_share": float(
                np.sum(weights[semantic_dim:] ** 2)
            ),

            "input_dimensions": int(
                model.active.sum()
            ),

            "pca_dimensions": model.feature_dim,

            "retained_variance": float(
                model.pca.explained_variance_ratio_.sum()
            ),

            "image_threshold": model.threshold,

            "parent_threshold": model.parent_threshold,

            "calibration_fpr": image_fpr(
                calibration_scores,
                model.threshold
            ),

            "calibration_parent_fpr": parent_fpr(
                calibration_scores,
                cal_parents,
                model.parent_threshold
            ),

            "audit_fpr": image_fpr(
                audit_scores,
                model.threshold
            ),

            "audit_parent_fpr": parent_fpr(
                audit_scores,
                audit_parents,
                model.threshold
            ),

            "audit_fpr_parent_policy": image_fpr(
                audit_scores,
                model.parent_threshold
            ),

            "audit_parent_fpr_parent_policy": parent_fpr(
                audit_scores,
                audit_parents,
                model.parent_threshold
            )
        }

        comparison.append(report)

        output = ARTIFACTS / f"{name}.joblib"

        joblib.dump(
            model,
            output,
            compress=3
        )

        model_hashes[name] = file_hash(output)

        full_scores = np.empty(
            len(validation),
            dtype=np.float64
        )

        full_scores[cal_mask] = calibration_scores

        full_scores[audit_mask] = audit_scores

        scored = val_manifest[
            [
                "sha256",
                "parent_id",
                "source",
                "augmentation"
            ]
        ].copy()

        scored["model"] = name

        scored["role"] = roles

        scored["score"] = full_scores

        scored["image_threshold"] = model.threshold

        scored["parent_threshold"] = model.parent_threshold

        score_records.append(scored)

        audit_df = scored.loc[audit_mask]

        for grouping in [

            "source",

            "augmentation"
        ]:

            for category, group in audit_df.groupby(
                grouping
            ):

                subgroup_records.append({

                    "model": name,

                    "grouping": grouping,

                    "category": category,

                    "images": len(group),

                    "image_policy_fpr": image_fpr(

                        group["score"].to_numpy(),

                        model.threshold
                    ),

                    "parent_policy_fpr": image_fpr(

                        group["score"].to_numpy(),

                        model.parent_threshold
                    )
                })

        for index, weight in enumerate(weights):

            weight_records.append({

                "model": name,

                "feature_index": index,

                "feature_group":

                "Semantic"

                if index < semantic_dim

                else "Forensic",

                "weight": float(weight)
            })

        print("PCA dimensions:", model.feature_dim)

        print(
            "Calibration FPR:",
            f'{report["calibration_fpr"]:.2%}'
        )

        print(
            "Audit FPR:",
            f'{report["audit_fpr"]:.2%}'
        )

    if old_models != model_snapshot():

        raise RuntimeError("Original artifacts changed")

    comparison_df = pd.DataFrame(comparison)

    comparison_df.to_csv(
        METRICS / "candidate_comparison.csv",
        index=False
    )

    pd.DataFrame(subgroup_records).to_csv(
        METRICS / "validation_subgroups.csv",
        index=False
    )

    pd.DataFrame(weight_records).to_csv(
        METRICS / "feature_weights.csv",
        index=False
    )

    pd.concat(

        score_records,

        ignore_index=True

    ).to_csv(
        ARTIFACTS / "validation_scores.csv",
        index=False
    )

    assignment = val_manifest[
        ["sha256", "parent_id", "source"]
    ].copy()

    assignment["role"] = roles

    assignment.to_csv(
        ARTIFACTS / "validation_assignment.csv",
        index=False
    )

    input_hashes = {}

    for filename in [

        "semantic_train.npy",
        "forensic_train.npy",
        "semantic_validation.npy",
        "forensic_validation.npy",
        "train_manifest.csv",
        "validation_manifest.csv",
        "feature_manifest.csv"

    ]:

        input_hashes[filename] = file_hash(
            CACHE / filename
        )

    summary = {

        "module": 20,

        "training_images": len(train),

        "validation_images": len(validation),

        "calibration_images": int(cal_mask.sum()),

        "audit_images": int(audit_mask.sum()),

        "calibration_parents": len(set(cal_parents)),

        "audit_parents": len(set(audit_parents)),

        "semantic_drift": stability[
            "semantic_drift"
        ],

        "forensic_drift": stability[
            "forensic_drift"
        ],

        "adaptive_semantic_share": stability[
            "semantic_share"
        ],

        "adaptive_forensic_share": stability[
            "forensic_share"
        ],

        "primary_candidate": config[
            "primary_candidate"
        ],

        "target_false_positive_rate": config[
            "target_false_positive_rate"
        ],

        "authentic_only_training": True,

        "authentic_only_calibration": True,

        "test_data_used": False,

        "synthetic_data_used_for_selection": False,

        "primary_candidate_predefined": True,

        "original_model_unchanged": True,

        "original_model_checksums": old_models,

        "candidate_model_checksums": model_hashes,

        "feature_input_checksums": input_hashes,

        "config_sha256": file_hash(CONFIG_PATH),

        "detector_source_sha256": file_hash(

            ROOT /
            "src/models/optimized_detector.py"
        ),

        "execution_time_seconds": round(

            time.perf_counter() - started,

            2
        ),

        "models": comparison
    }

    with open(

        METRICS / "training_summary.json",

        "w",

        encoding="utf-8"

    ) as file:

        json.dump(
            summary,
            file,
            indent=4
        )

    chart = comparison_df.set_index(
        "model"
    )[
        [
            "calibration_fpr",
            "audit_fpr",
            "audit_fpr_parent_policy"
        ]
    ] * 100

    ax = chart.plot.bar(

        figsize=(12, 7),

        color=["#94a3b8", "#2563eb", "#16a34a"]
    )

    ax.axhline(
        5,
        color="#dc2626",
        linestyle="--",
        label="5% target"
    )

    ax.set_title(
        "Authentic Validation False Positive Rates"
    )

    ax.set_ylabel("False positive rate (%)")

    ax.set_xlabel("Candidate model")

    ax.legend()

    plt.xticks(
        rotation=20,
        ha="right"
    )

    plt.tight_layout()

    plt.savefig(

        FIGURES / "candidate_comparison.png",

        dpi=200,

        bbox_inches="tight"
    )

    plt.close()

    print("\nMODEL COMPARISON")

    print(

        comparison_df[
            [
                "model",
                "semantic_share",
                "forensic_share",
                "pca_dimensions",
                "calibration_fpr",
                "audit_fpr",
                "audit_fpr_parent_policy"
            ]
        ].to_string(index=False)
    )

    print("\nOPTIMIZED MODEL TRAINING SUCCESSFUL")


if __name__ == "__main__":
    main()