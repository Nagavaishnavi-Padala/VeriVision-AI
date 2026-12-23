import json

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest

from scripts.extend_authentic_dataset import (
    file_hash,
    model_snapshot
)

from src.models.optimized_detector import (
    calibrated_threshold
)


ROOT = Path(__file__).resolve().parents[1]

ARTIFACTS = ROOT / "artifacts/optimization_v2"

METRICS = ROOT / "results/metrics/optimized_models"

CACHE = ROOT / "features_cache/optimization_v2"


@pytest.fixture(scope="module")
def summary():

    with open(
        METRICS / "training_summary.json",
        encoding="utf-8"
    ) as file:

        return json.load(file)


@pytest.fixture(scope="module")
def scores():

    return pd.read_csv(

        ARTIFACTS / "validation_scores.csv"
    )


def test_candidate_count(summary):

    assert len(summary["models"]) == 5


def test_training_protocol(summary):

    assert summary["authentic_only_training"]

    assert summary["authentic_only_calibration"]

    assert not summary["test_data_used"]

    assert not summary[
        "synthetic_data_used_for_selection"
    ]


def test_primary_candidate(summary):

    assert summary["primary_candidate"] == (
        "stability_aware"
    )

    assert summary["primary_candidate_predefined"]


def test_validation_parent_separation():

    df = pd.read_csv(

        ARTIFACTS / "validation_assignment.csv"
    )

    assert set(df["role"]) == {

        "calibration",
        "audit"
    }

    assert df.groupby(

        "parent_id"

    )["role"].nunique().max() == 1


def test_validation_counts(summary):

    assert (

        summary["calibration_images"]

        + summary["audit_images"]

    ) == summary["validation_images"]

    assert (

        summary["calibration_parents"]

        + summary["audit_parents"]

    ) == 700


def test_adaptive_weights(summary):

    semantic = summary["adaptive_semantic_share"]

    forensic = summary["adaptive_forensic_share"]

    assert 0.5 <= semantic <= 0.9

    assert np.isclose(
        semantic + forensic,
        1.0
    )


def test_feature_weights(summary):

    for record in summary["models"]:

        model = joblib.load(

            ARTIFACTS /
            f'{record["model"]}.joblib'
        )

        assert np.isfinite(model.weights).all()

        assert np.all(model.weights >= 0)

        assert np.isclose(

            np.sum(model.weights ** 2),

            1.0
        )


def test_threshold_calibration(summary, scores):

    for record in summary["models"]:

        calibration = scores[

            (scores["model"] == record["model"])

            & (scores["role"] == "calibration")
        ]

        alpha = summary[
            "target_false_positive_rate"
        ]

        expected = calibrated_threshold(

            calibration["score"],

            alpha
        )

        assert np.isclose(

            expected,

            record["image_threshold"]
        )

        parent_scores = calibration.groupby(

            "parent_id"

        )["score"].max()

        parent_expected = calibrated_threshold(

            parent_scores,

            alpha
        )

        assert np.isclose(

            parent_expected,

            record["parent_threshold"]
        )


def test_calibration_false_positive_rate(summary):

    alpha = summary[
        "target_false_positive_rate"
    ]

    for record in summary["models"]:

        assert record["calibration_fpr"] <= alpha

        assert record["calibration_parent_fpr"] <= alpha


def test_saved_model_prediction(summary):

    semantic = np.load(

        CACHE / "semantic_validation.npy"
    )[:10]

    forensic = np.load(

        CACHE / "forensic_validation.npy"
    )[:10]

    features = np.concatenate(

        [semantic, forensic],

        axis=1
    )

    for record in summary["models"]:

        model = joblib.load(

            ARTIFACTS /
            f'{record["model"]}.joblib'
        )

        scores = model.anomaly_scores(features)

        predictions = model.predict(features)

        assert scores.shape == (10,)

        assert predictions.shape == (10,)

        assert np.isfinite(scores).all()

        np.testing.assert_array_equal(

            predictions,

            (
                scores > model.threshold
            ).astype(int)
        )


def test_artifact_integrity(summary):

    for name, digest in summary[

        "candidate_model_checksums"

    ].items():

        assert file_hash(

            ARTIFACTS / f"{name}.joblib"

        ) == digest

    for name, digest in summary[

        "feature_input_checksums"

    ].items():

        assert file_hash(

            CACHE / name

        ) == digest


def test_original_model_unchanged(summary):

    assert summary["original_model_unchanged"]

    assert model_snapshot() == summary[

        "original_model_checksums"
    ]


def test_dashboard():

    assert (

        ROOT /

        "results/figures/optimized_models/"

        "candidate_comparison.png"

    ).is_file()