import json

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from scripts.extend_authentic_dataset import (
    model_snapshot
)


ROOT = Path(__file__).resolve().parents[1]

CACHE = ROOT / "features_cache/optimization_v2"

METRICS = ROOT / "results/metrics/optimized_features"


@pytest.fixture(scope="module")
def manifest():

    return pd.read_csv(
        CACHE / "feature_manifest.csv"
    )


@pytest.fixture(scope="module")
def summary():

    with open(
        METRICS / "optimized_features_summary.json",
        encoding="utf-8"
    ) as file:

        return json.load(file)


def test_feature_count(manifest, summary):

    assert len(manifest) == summary["total_images"]


def test_authentic_only(manifest):

    assert set(manifest["label"]) == {0}


def test_no_test_data(manifest, summary):

    assert set(manifest["split"]) == {
        "train", "validation"
    }

    assert summary["test_data_used"] is False


def test_parent_separation(manifest):

    assert manifest.groupby(
        "parent_id"
    )["split"].nunique().max() == 1


@pytest.mark.parametrize(
    "group,dimension",
    [
        ("semantic", 384),
        ("forensic", 72)
    ]
)
def test_feature_matrix(
    manifest,
    group,
    dimension
):

    features = np.load(
        CACHE / f"{group}_features.npy"
    )

    assert features.shape == (
        len(manifest), dimension
    )

    assert features.dtype == np.float32

    assert np.isfinite(features).all()


@pytest.mark.parametrize(
    "split",
    ["train", "validation"]
)
def test_split_alignment(manifest, split):

    subset = manifest[
        manifest["split"] == split
    ].reset_index(drop=True)

    saved_manifest = pd.read_csv(
        CACHE / f"{split}_manifest.csv"
    )

    assert subset["sha256"].equals(
        saved_manifest["sha256"]
    )

    mask = manifest["split"].eq(split).to_numpy()

    for group in ["semantic", "forensic"]:

        full = np.load(
            CACHE / f"{group}_features.npy"
        )

        features = np.load(
            CACHE / f"{group}_{split}.npy"
        )

        np.testing.assert_array_equal(
            full[mask],
            features
        )


def test_existing_features_reused(
    manifest,
    summary
):

    reused = 0

    for split in ["train", "validation"]:

        old_manifest = pd.read_csv(

            ROOT / "features_cache/semantic"
            / f"{split}_manifest.csv"
        )

        old_lookup = {

            value: index

            for index, value in enumerate(
                old_manifest["sha256"]
            )
        }

        for group in ["semantic", "forensic"]:

            old_features = np.load(

                ROOT / "features_cache"
                / group / f"{split}_features.npy"
            )

            new_features = np.load(
                CACHE / f"{group}_features.npy"
            )

            for index, row in manifest.iterrows():

                if row["split"] != split:
                    continue

                if row["sha256"] not in old_lookup:
                    continue

                old_index = old_lookup[
                    row["sha256"]
                ]

                np.testing.assert_array_equal(
                    old_features[old_index],
                    new_features[index]
                )

                if group == "semantic":
                    reused += 1

    assert reused == summary["reused_features"]


def test_model_unchanged(summary):

    assert summary["model_artifacts_unchanged"]

    assert model_snapshot() == summary["model_checksums"]


def test_stability_analysis():

    with open(
        METRICS / "stability_summary.json",
        encoding="utf-8"
    ) as file:

        summary = json.load(file)

    assert summary["feature_dimensions_analyzed"] == 456

    assert not summary["test_data_used"]

    assert not summary["validation_used"]

    df = pd.read_csv(
        METRICS / "transformation_stability.csv"
    )

    assert set(df["feature_group"]) == {
        "Semantic", "Forensic"
    }

    assert np.isfinite(
        df["median_standardized_drift"]
    ).all()


def test_dashboard():

    assert (

        ROOT /
        "results/figures/optimized_features/"
        "transformation_stability.png"

    ).is_file()