import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest


ROOT = Path(__file__).resolve().parents[1]

CACHE = ROOT / "features_cache/semantic"


@pytest.fixture(scope="module")
def features():

    return np.load(
        CACHE / "semantic_features.npy",
        allow_pickle=False
    )


@pytest.fixture(scope="module")
def manifest():

    return pd.read_csv(
        CACHE / "feature_manifest.csv"
    )


@pytest.fixture(scope="module")
def summary():

    with open(
        ROOT / "results/metrics/semantic_summary.json",
        encoding="utf-8"
    ) as file:

        return json.load(file)


def test_feature_shape(features, manifest):

    assert features.shape == (
        len(manifest),
        384
    )


def test_feature_dtype(features):

    assert features.dtype == np.float32


def test_finite_values(features):

    assert np.isfinite(features).all()


def test_nonzero_embeddings(features):

    norms = np.linalg.norm(
        features,
        axis=1
    )

    assert np.all(norms > 0)


def test_feature_variation(features):

    assert np.any(
        np.std(features, axis=0) > 0
    )


def test_manifest_alignment(manifest):

    original = pd.read_csv(
        ROOT / "data/splits/clean_manifest.csv"
    )

    pd.testing.assert_frame_equal(
        manifest,
        original
    )


def test_frozen_model(summary):

    assert summary["trainable_parameters"] == 0

    assert summary["frozen"]

    assert summary["evaluation_mode"]


def test_authentic_training(manifest):

    train = manifest[
        manifest["split"] == "train"
    ]

    assert train["label"].eq(0).all()


def test_authentic_validation(manifest):

    validation = manifest[
        manifest["split"] == "validation"
    ]

    assert validation["label"].eq(0).all()


@pytest.mark.parametrize(
    "split",
    ["train", "validation", "test"]
)
def test_split_features(
    features,
    manifest,
    split
):

    mask = (
        manifest["split"].to_numpy() == split
    )

    actual = np.load(
        CACHE / f"{split}_features.npy",
        allow_pickle=False
    )

    np.testing.assert_array_equal(
        actual,
        features[mask]
    )

    split_manifest = pd.read_csv(
        CACHE / f"{split}_manifest.csv"
    )

    expected_manifest = (
        manifest.loc[mask]
        .reset_index(drop=True)
    )

    pd.testing.assert_frame_equal(
        split_manifest,
        expected_manifest
    )
