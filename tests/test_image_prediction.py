from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from PIL import Image

from src.models.image_predictor import (
    ImagePredictor,
    validate_input_image
)


ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def predictor():

    return ImagePredictor()


@pytest.fixture(scope="module")
def sample_path():

    manifest = pd.read_csv(
        ROOT / "data/splits/clean_validation.csv"
    )

    return ROOT / manifest.iloc[0]["image_path"]


@pytest.fixture(scope="module")
def extracted(predictor, sample_path):

    return predictor.extract_features(
        sample_path
    )


def test_valid_image(tmp_path):

    path = tmp_path / "valid.png"

    Image.new(
        "RGB",
        (128, 128)
    ).save(path)

    information = validate_input_image(path)

    assert information["width"] == 128

    assert information["height"] == 128

    assert information["format"] == "PNG"


def test_missing_image(tmp_path):

    with pytest.raises(FileNotFoundError):

        validate_input_image(
            tmp_path / "missing.jpg"
        )


def test_corrupted_image(tmp_path):

    path = tmp_path / "corrupted.png"

    path.write_bytes(
        b"invalid image content"
    )

    with pytest.raises(ValueError):

        validate_input_image(path)


def test_small_image(tmp_path):

    path = tmp_path / "small.png"

    Image.new(
        "RGB",
        (10, 10)
    ).save(path)

    with pytest.raises(ValueError):

        validate_input_image(path)


def test_image_size_limit(tmp_path):

    path = tmp_path / "large.png"

    Image.new(
        "RGB",
        (128, 128)
    ).save(path)

    with pytest.raises(ValueError):

        validate_input_image(
            path,
            max_image_size_mb=0.000001
        )


def test_artifact_compatibility(predictor):

    assert predictor.fusion.fitted

    assert predictor.detector.fitted

    assert predictor.fusion.output_dim == 284

    assert predictor.detector.feature_dim == 284

    assert np.isfinite(predictor.threshold)


def test_semantic_consistency(extracted):

    cached = np.load(
        ROOT
        / "features_cache/semantic/validation_features.npy",
        allow_pickle=False
    )[0]

    actual = extracted["semantic"]

    assert actual.shape == (384,)

    assert np.isfinite(actual).all()

    relative_error = (
        np.linalg.norm(actual - cached)
        / max(np.linalg.norm(cached), 1e-12)
    )

    assert relative_error < 0.01


def test_forensic_consistency(extracted):

    cached = np.load(
        ROOT
        / "features_cache/forensic/validation_features.npy",
        allow_pickle=False
    )[0]

    actual = extracted["forensic"]

    assert actual.shape == (72,)

    np.testing.assert_allclose(
        actual,
        cached,
        rtol=1e-5,
        atol=1e-7
    )


def test_fusion_consistency(extracted):

    cached = np.load(
        ROOT
        / "features_cache/fusion/validation_features.npy",
        allow_pickle=False
    )[0]

    actual = extracted["fused"][0]

    assert actual.shape == (284,)

    assert np.isfinite(actual).all()

    relative_error = (
        np.linalg.norm(actual - cached)
        / max(np.linalg.norm(cached), 1e-12)
    )

    assert relative_error < 0.02


def test_prediction_score(predictor, extracted):

    result = predictor.predict_features(
        extracted["fused"]
    )

    expected_score = (
        predictor.detector.anomaly_scores(
            extracted["fused"]
        )[0]
    )

    assert np.isclose(
        result["anomaly_score"],
        expected_score
    )

    assert result["prediction"] == int(
        expected_score > predictor.threshold
    )


def test_end_to_end_prediction(
    predictor,
    sample_path
):

    result = predictor.predict_image(
        sample_path
    )

    assert result["prediction"] in [0, 1]

    assert result["semantic_dimensions"] == 384

    assert result["forensic_dimensions"] == 72

    assert result["fused_dimensions"] == 284

    assert np.isfinite(
        result["anomaly_score"]
    )

    assert result["prediction"] == int(
        result["anomaly_score"]
        > result["threshold"]
    )

    assert result["processing_time_seconds"] >= 0

    assert result["image_name"] == sample_path.name