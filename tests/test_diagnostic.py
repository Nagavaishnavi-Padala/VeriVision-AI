
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest


ROOT = Path(__file__).resolve().parents[1]

METRICS = ROOT / "results" / "metrics" / "diagnostic"

PRIVATE = ROOT / "artifacts" / "diagnostic"

FIGURES = ROOT / "results" / "figures" / "diagnostic"


@pytest.fixture
def summary():

    path = METRICS / "diagnostic_summary.json"

    assert path.exists()

    return json.loads(
        path.read_text(encoding="utf-8")
    )


@pytest.fixture
def predictions():

    path = PRIVATE / "diagnostic_predictions.csv"

    if not path.exists():
        pytest.skip(
            "Private diagnostic predictions unavailable"
        )

    return pd.read_csv(path)


def test_all_images_evaluated(summary):

    assert summary["images_discovered"] == 32

    assert summary["images_evaluated"] == 32


def test_no_failed_images(summary):

    assert summary["failed_images"] == 0


def test_prediction_count(predictions):

    assert len(predictions) == 32


def test_ground_truth_distribution(predictions):

    counts = predictions["actual_label"].value_counts()

    assert counts[0] == 25

    assert counts[1] == 7


def test_valid_anomaly_scores(predictions):

    scores = predictions["anomaly_score"]

    assert np.isfinite(scores).all()


def test_prediction_threshold_consistency(predictions):

    expected = (
        predictions["anomaly_score"]
        > predictions["threshold"]
    ).astype(int)

    assert (
        expected == predictions["predicted_label"]
    ).all()


def test_confusion_matrix(predictions):

    actual = predictions["actual_label"]

    predicted = predictions["predicted_label"]

    tn = ((actual == 0) & (predicted == 0)).sum()

    fp = ((actual == 0) & (predicted == 1)).sum()

    fn = ((actual == 1) & (predicted == 0)).sum()

    tp = ((actual == 1) & (predicted == 1)).sum()

    assert tn == 11

    assert fp == 14

    assert fn == 2

    assert tp == 5


def test_diagnostic_accuracy(predictions):

    accuracy = (
        predictions["actual_label"]
        == predictions["predicted_label"]
    ).mean()

    assert accuracy == pytest.approx(0.50)


def test_model_not_modified(summary):

    assert summary["model_retrained"] is False

    assert summary["threshold_modified"] is False

    assert summary["artifact_integrity"]["unchanged"] is True


def test_dashboard_generated():

    path = FIGURES / "diagnostic_dashboard.png"

    assert path.exists()

    assert path.stat().st_size > 0

    with path.open("rb") as file:

        assert file.read(8) == b"\x89PNG\r\n\x1a\n"
