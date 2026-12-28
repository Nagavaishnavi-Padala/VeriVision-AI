
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest


ROOT = Path(__file__).resolve().parents[1]

METRICS = ROOT / "results/metrics/feature_analysis"

PRIVATE = ROOT / "artifacts/feature_analysis"

FIGURES = ROOT / "results/figures/feature_analysis"


@pytest.fixture
def summary():

    return json.loads(
        (
            METRICS
            / "feature_analysis_summary.json"
        ).read_text(encoding="utf-8")
    )


@pytest.fixture
def transformation_summary():

    return json.loads(
        (
            METRICS
            / "transformation_summary.json"
        ).read_text(encoding="utf-8")
    )


def test_diagnostic_image_count(summary):

    assert summary["images"] == 32

    assert summary["authentic_images"] == 25

    assert summary["synthetic_images"] == 7


def test_feature_dimensions(summary):

    assert summary["semantic_dimensions"] == 384

    assert summary["forensic_dimensions"] == 72


def test_cached_semantic_features():

    path = PRIVATE / "semantic_features.npy"

    if not path.exists():

        pytest.skip(
            "Private feature cache unavailable"
        )

    features = np.load(path)

    assert features.shape == (32, 384)

    assert np.isfinite(features).all()


def test_cached_forensic_features():

    path = PRIVATE / "forensic_features.npy"

    if not path.exists():

        pytest.skip(
            "Private feature cache unavailable"
        )

    features = np.load(path)

    assert features.shape == (32, 72)

    assert np.isfinite(features).all()


def test_three_detector_configurations(summary):

    assert len(summary["models"]) == 3

    names = {
        model["model"]
        for model in summary["models"]
    }

    assert names == {
        "Semantic-only",
        "Forensic-only",
        "Existing fusion"
    }


def test_valid_model_metrics(summary):

    for model in summary["models"]:

        for metric in [
            "accuracy",
            "balanced_accuracy",
            "precision",
            "recall",
            "f1_score",
            "roc_auc",
            "false_positive_rate"
        ]:

            assert 0 <= model[metric] <= 1


def test_existing_fusion_baseline(summary):

    model = next(
        model
        for model in summary["models"]
        if model["model"] == "Existing fusion"
    )

    assert model["accuracy"] == pytest.approx(
        0.50
    )

    assert model["false_positive_rate"] == (
        pytest.approx(0.56)
    )


def test_authentic_only_training(summary):

    assert summary["experimental_training"] == (
        "authentic_only"
    )

    assert (
        summary["diagnostic_threshold_tuning"]
        is False
    )


def test_original_model_integrity(summary):

    assert (
        summary["deployed_model_retrained"]
        is False
    )

    assert (
        summary["artifact_integrity"]["unchanged"]
        is True
    )


def test_transformation_coverage(
    transformation_summary
):

    assert (
        transformation_summary["original_images"]
        == 8
    )

    assert (
        transformation_summary[
            "successful_evaluations"
        ] == 56
    )

    assert (
        transformation_summary["failed_evaluations"]
        == 0
    )

    assert (
        transformation_summary[
            "complete_paired_images"
        ] == 8
    )


def test_original_photographs_preserved(
    transformation_summary
):

    assert (
        transformation_summary[
            "original_images_unchanged"
        ] is True
    )


def test_original_transformation_consistency():

    frame = pd.read_csv(
        METRICS / "transformation_comparison.csv"
    )

    original = frame[
        frame["condition"] == "original"
    ].iloc[0]

    assert original["mean_score_change"] == (
        pytest.approx(0.0)
    )

    assert original["mean_semantic_similarity"] == (
        pytest.approx(1.0, abs=1e-6)
    )

    assert original["false_positive_rate"] == (
        pytest.approx(0.50)
    )


def test_feature_analysis_dashboard():

    path = (
        FIGURES / "feature_analysis_dashboard.png"
    )

    assert path.exists()

    assert path.stat().st_size > 0

    with path.open("rb") as file:

        assert file.read(8) == (
            b"\x89PNG\r\n\x1a\n"
        )
