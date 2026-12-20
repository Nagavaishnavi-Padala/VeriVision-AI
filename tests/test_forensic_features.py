import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from PIL import Image

from src.features.forensic_extractor import (
    ForensicFeatureExtractor,
    FEATURE_NAMES
)


ROOT = Path(__file__).resolve().parents[1]

CACHE = ROOT / "features_cache/forensic"


@pytest.fixture(scope="module")
def features():

    return np.load(
        CACHE / "forensic_features.npy",
        allow_pickle=False
    )


@pytest.fixture(scope="module")
def manifest():

    return pd.read_csv(
        CACHE / "feature_manifest.csv"
    )


@pytest.fixture
def sample_image(tmp_path):

    rng = np.random.default_rng(42)

    pixels = rng.integers(
        0, 256,
        size=(300, 400, 3),
        dtype=np.uint8
    )

    path = tmp_path / "sample.png"

    Image.fromarray(pixels).save(path)

    return path


def test_single_image_extraction(sample_image):

    extractor = ForensicFeatureExtractor()

    features = extractor.extract_single(
        sample_image
    )

    assert features.shape == (72,)

    assert np.isfinite(features).all()


def test_deterministic_features(sample_image):

    extractor = ForensicFeatureExtractor()

    first = extractor.extract_single(
        sample_image
    )

    second = extractor.extract_single(
        sample_image
    )

    np.testing.assert_allclose(
        first, second
    )


def test_constant_image(tmp_path):

    path = tmp_path / "constant.png"

    Image.new(
        "RGB",
        (128, 128),
        (128, 128, 128)
    ).save(path)

    extractor = ForensicFeatureExtractor()

    features = extractor.extract_single(path)

    assert features.shape == (72,)

    assert np.isfinite(features).all()


def test_patch_dimensions():

    extractor = ForensicFeatureExtractor()

    image = np.zeros(
        (300, 400, 3),
        dtype=np.uint8
    )

    patches = extractor.extract_patches(image)

    assert len(patches) == 5

    assert all(
        patch.shape == (128, 128, 3)
        for patch in patches
    )


def test_feature_names():

    with open(
        CACHE / "feature_names.json",
        encoding="utf-8"
    ) as file:

        saved_names = json.load(file)

    assert saved_names == FEATURE_NAMES

    assert len(saved_names) == 72

    assert len(set(saved_names)) == 72


def test_feature_matrix(features, manifest):

    assert features.shape == (
        len(manifest), 72
    )

    assert features.dtype == np.float32

    assert np.isfinite(features).all()


def test_feature_variation(features):

    assert np.any(
        features.std(axis=0) > 0
    )


def test_semantic_alignment(manifest):

    semantic_manifest = pd.read_csv(
        ROOT
        / "features_cache/semantic/feature_manifest.csv"
    )

    clean_manifest = pd.read_csv(
        ROOT
        / "data/splits/clean_manifest.csv"
    )

    pd.testing.assert_frame_equal(
        manifest,
        semantic_manifest
    )

    pd.testing.assert_frame_equal(
        manifest,
        clean_manifest
    )


@pytest.mark.parametrize(
    "split",
    ["train", "validation", "test"]
)
def test_split_alignment(
    features, manifest, split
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

    actual_manifest = pd.read_csv(
        CACHE / f"{split}_manifest.csv"
    )

    expected_manifest = (
        manifest.loc[mask]
        .reset_index(drop=True)
    )

    pd.testing.assert_frame_equal(
        actual_manifest,
        expected_manifest
    )


def test_zero_shot_protocol(manifest):

    train = manifest[
        manifest["split"] == "train"
    ]

    validation = manifest[
        manifest["split"] == "validation"
    ]

    assert train["label"].eq(0).all()

    assert validation["label"].eq(0).all()