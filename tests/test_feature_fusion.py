import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest

from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA


ROOT = Path(__file__).resolve().parents[1]

CACHE = ROOT / "features_cache/fusion"


@pytest.fixture(scope="module")
def data():

    semantic = np.load(
        ROOT / "features_cache/semantic/semantic_features.npy",
        allow_pickle=False
    )

    forensic = np.load(
        ROOT / "features_cache/forensic/forensic_features.npy",
        allow_pickle=False
    )

    manifest = pd.read_csv(
        CACHE / "feature_manifest.csv"
    )

    combined = np.load(
        CACHE / "pre_pca_features.npy",
        allow_pickle=False
    )

    reduced = np.load(
        CACHE / "fused_features.npy",
        allow_pickle=False
    )

    # Load only our locally generated artifact.

    pipeline = joblib.load(
        ROOT / "artifacts/fusion/fusion_pipeline.joblib"
    )

    with open(
        ROOT / "results/metrics/fusion_summary.json",
        encoding="utf-8"
    ) as file:

        summary = json.load(file)

    return {
        "semantic": semantic,
        "forensic": forensic,
        "manifest": manifest,
        "combined": combined,
        "reduced": reduced,
        "pipeline": pipeline,
        "summary": summary
    }


def training_mask(data):

    return (
        data["manifest"]["split"].to_numpy()
        == "train"
    )


def test_manifest_alignment(data):

    original = pd.read_csv(
        ROOT / "data/splits/clean_manifest.csv"
    )

    pd.testing.assert_frame_equal(
        data["manifest"],
        original
    )

    for feature_type in ["semantic", "forensic"]:

        manifest = pd.read_csv(
            ROOT
            / "features_cache"
            / feature_type
            / "feature_manifest.csv"
        )

        pd.testing.assert_frame_equal(
            data["manifest"],
            manifest
        )


def test_feature_dimensions(data):

    total = len(data["manifest"])

    assert data["combined"].shape == (total, 456)

    assert data["reduced"].shape == (
        total,
        data["pipeline"].output_dim
    )

    assert data["reduced"].dtype == np.float32

    assert np.isfinite(data["combined"]).all()

    assert np.isfinite(data["reduced"]).all()


def test_authentic_training_only(data):

    mask = training_mask(data)

    train = data["manifest"].loc[mask]

    assert train["label"].eq(0).all()

    assert (
        data["pipeline"].training_samples
        == len(train)
    )

    assert data["summary"]["fit_split"] == "train"

    assert data["summary"]["fit_labels"] == [0]


def test_scalers_fitted_on_training(data):

    mask = training_mask(data)

    pipeline = data["pipeline"]

    pairs = [
        (
            data["semantic"],
            pipeline.semantic_scaler
        ),
        (
            data["forensic"],
            pipeline.forensic_scaler
        )
    ]

    for features, scaler in pairs:

        expected = StandardScaler().fit(
            features[mask].astype(np.float64)
        )

        np.testing.assert_allclose(
            scaler.mean_,
            expected.mean_
        )

        np.testing.assert_allclose(
            scaler.var_,
            expected.var_
        )

        assert scaler.n_samples_seen_ == mask.sum()


def test_group_weighting(data):

    pipeline = data["pipeline"]

    expected_semantic = (
        1.0 / np.sqrt(384)
    )

    expected_forensic = (
        1.0 / np.sqrt(72)
    )

    assert np.isclose(
        pipeline.semantic_weight,
        expected_semantic
    )

    assert np.isclose(
        pipeline.forensic_weight,
        expected_forensic
    )


def test_pca_variance_retention(data):

    pca = data["pipeline"].pca

    ratios = pca.explained_variance_ratio_

    assert ratios.sum() >= 0.95 - 1e-10

    assert 0 < pca.n_components_ <= 456

    if len(ratios) > 1:

        assert ratios[:-1].sum() <= 0.95 + 1e-10


def test_pca_training_only(data):

    mask = training_mask(data)

    pipeline = data["pipeline"]

    combined_train = (
        pipeline.transform_before_pca(
            data["semantic"][mask],
            data["forensic"][mask]
        )
    )

    expected_pca = PCA(
        n_components=0.95,
        svd_solver="full"
    ).fit(combined_train)

    assert pipeline.pca.n_samples_ == mask.sum()

    np.testing.assert_allclose(
        pipeline.pca.mean_,
        expected_pca.mean_,
        atol=1e-10
    )

    np.testing.assert_allclose(
        pipeline.pca.explained_variance_ratio_,
        expected_pca.explained_variance_ratio_,
        rtol=1e-7
    )


def test_transform_reproducibility(data):

    pipeline = data["pipeline"]

    expected = pipeline.transform(
        data["semantic"],
        data["forensic"]
    )

    np.testing.assert_allclose(
        expected,
        data["reduced"],
        rtol=1e-5,
        atol=1e-7
    )


@pytest.mark.parametrize(
    "split",
    ["train", "validation", "test"]
)
def test_split_alignment(data, split):

    manifest = data["manifest"]

    mask = (
        manifest["split"].to_numpy() == split
    )

    actual = np.load(
        CACHE / f"{split}_features.npy",
        allow_pickle=False
    )

    np.testing.assert_array_equal(
        actual,
        data["reduced"][mask]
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


def test_single_image_transformation(data):

    pipeline = data["pipeline"]

    output = pipeline.transform(
        data["semantic"][0],
        data["forensic"][0]
    )

    assert output.shape == (
        1,
        pipeline.output_dim
    )

    np.testing.assert_allclose(
        output[0],
        data["reduced"][0],
        rtol=1e-5,
        atol=1e-7
    )