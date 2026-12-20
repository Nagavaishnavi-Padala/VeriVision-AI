import hashlib
import json
import math
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest

from sklearn.base import clone


ROOT = Path(__file__).resolve().parents[1]

CACHE = ROOT / "features_cache/fusion"

ARTIFACTS = ROOT / "artifacts/anomaly"


def file_hash(path):

    with open(path, "rb") as file:

        return hashlib.file_digest(
            file,
            "sha256"
        ).hexdigest()


@pytest.fixture(scope="module")
def data():

    detector = joblib.load(
        ARTIFACTS / "isolation_forest.joblib"
    )

    train = np.load(
        CACHE / "train_features.npy",
        allow_pickle=False
    )

    validation = np.load(
        CACHE / "validation_features.npy",
        allow_pickle=False
    )

    train_manifest = pd.read_csv(
        CACHE / "train_manifest.csv"
    )

    validation_manifest = pd.read_csv(
        CACHE / "validation_manifest.csv"
    )

    with open(
        ROOT / "results/metrics/anomaly_summary.json",
        encoding="utf-8"
    ) as file:

        summary = json.load(file)

    with open(
        ARTIFACTS / "threshold.json",
        encoding="utf-8"
    ) as file:

        threshold_information = json.load(file)

    return {
        "detector": detector,
        "train": train,
        "validation": validation,
        "train_manifest": train_manifest,
        "validation_manifest": validation_manifest,
        "summary": summary,
        "threshold_information": threshold_information
    }


def test_model_fitted(data):

    detector = data["detector"]

    assert detector.fitted

    assert detector.feature_dim == 284

    assert detector.training_samples == 3500

    assert detector.calibration_samples == 500

    assert len(detector.model.estimators_) == 200

    assert detector.model.max_samples_ == 256


def test_authentic_training_only(data):

    assert data["train_manifest"]["label"].eq(0).all()

    assert data["train_manifest"]["split"].eq(
        "train"
    ).all()

    assert len(data["train"]) == 3500

    assert data["summary"]["fit_labels"] == [0]


def test_authentic_calibration_only(data):

    manifest = data["validation_manifest"]

    assert manifest["label"].eq(0).all()

    assert manifest["split"].eq(
        "validation"
    ).all()

    assert len(data["validation"]) == 500

    assert data["summary"]["test_data_used"] is False

    hashes = pd.concat([
        data["train_manifest"]["sha256"],
        manifest["sha256"]
    ])

    assert hashes.is_unique


def test_anomaly_score_values(data):

    detector = data["detector"]

    scores = detector.anomaly_scores(
        data["validation"]
    )

    assert scores.shape == (500,)

    assert np.isfinite(scores).all()

    expected = -detector.model.score_samples(
        data["validation"]
    )

    np.testing.assert_allclose(
        scores,
        expected
    )


def test_calibrated_threshold(data):

    detector = data["detector"]

    scores = detector.anomaly_scores(
        data["validation"]
    )

    rank = math.ceil(
        (len(scores) + 1)
        * (1 - detector.target_false_positive_rate)
    )

    expected = np.sort(scores)[rank - 1]

    assert detector.calibration_rank == rank

    assert np.isclose(
        detector.threshold,
        expected
    )


def test_validation_false_positive_rate(data):

    detector = data["detector"]

    predictions = detector.predict(
        data["validation"]
    )

    observed_rate = predictions.mean()

    assert observed_rate <= 0.05

    assert np.isclose(
        observed_rate,
        detector.validation_false_positive_rate
    )

    assert np.isclose(
        observed_rate,
        data["summary"]["validation_false_positive_rate"]
    )


def test_prediction_rule(data):

    detector = data["detector"]

    scores = detector.anomaly_scores(
        data["train"]
    )

    expected = (
        scores > detector.threshold
    ).astype(np.int32)

    actual = detector.predict(
        data["train"]
    )

    assert set(np.unique(actual)).issubset(
        {0, 1}
    )

    np.testing.assert_array_equal(
        actual,
        expected
    )


def test_single_image_prediction(data):

    detector = data["detector"]

    sample = data["validation"][0]

    score = detector.anomaly_scores(sample)

    prediction = detector.predict(sample)

    assert score.shape == (1,)

    assert prediction.shape == (1,)

    assert prediction[0] in [0, 1]

    assert np.isfinite(score).all()


def test_saved_calibration_scores(data):

    scores = pd.read_csv(
        ROOT
        / "results/metrics/anomaly_calibration_scores.csv"
    )

    assert len(scores) == 4000

    assert set(scores["split"]) == {
        "train",
        "validation"
    }

    assert scores["label"].eq(0).all()

    detector = data["detector"]

    for split in ["train", "validation"]:

        expected = detector.anomaly_scores(
            data[split]
        )

        actual = scores.loc[
            scores["split"] == split,
            "anomaly_score"
        ].to_numpy()

        np.testing.assert_allclose(
            actual,
            expected
        )

        actual_paths = scores.loc[
            scores["split"] == split,
            "image_path"
        ].tolist()

        assert actual_paths == data[
            f"{split}_manifest"
        ]["image_path"].tolist()


def test_artifact_integrity(data):

    summary = data["summary"]

    threshold = data["threshold_information"]

    model_hash = file_hash(
        ARTIFACTS / "isolation_forest.joblib"
    )

    fusion_hash = file_hash(
        ROOT / "artifacts/fusion/fusion_pipeline.joblib"
    )

    assert model_hash == summary["model_sha256"]

    assert model_hash == threshold["model_sha256"]

    assert fusion_hash == summary[
        "fusion_pipeline_sha256"
    ]

    assert fusion_hash == threshold[
        "fusion_pipeline_sha256"
    ]

    assert np.isclose(
        threshold["threshold"],
        data["detector"].threshold
    )

    assert file_hash(
        CACHE / "train_features.npy"
    ) == summary["train_features_sha256"]


def test_training_reproducibility(data):

    detector = data["detector"]

    reference = clone(
        detector.model
    )

    reference.fit(
        data["train"]
    )

    expected = -reference.score_samples(
        data["validation"]
    )

    actual = detector.anomaly_scores(
        data["validation"]
    )

    np.testing.assert_allclose(
        actual,
        expected,
        rtol=1e-7,
        atol=1e-10
    )