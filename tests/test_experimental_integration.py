
import json
from pathlib import Path

import pandas as pd
import pytest

from backend.experimental_service import MODEL_NAMES


ROOT = Path(__file__).resolve().parents[1]

METRICS = ROOT / "results/metrics/website_integration"


@pytest.fixture
def summary():

    return json.loads(
        (METRICS / "website_integration_summary.json")
        .read_text(encoding="utf-8")
    )


@pytest.fixture
def predictions():

    return pd.read_csv(
        METRICS / "integration_predictions.csv"
    )


def test_model_registry():

    assert len(MODEL_NAMES) == 13
    assert "original_fusion" in MODEL_NAMES


def test_all_models_available(summary):

    assert summary["models_available"] == 13


def test_all_models_tested(summary):

    assert summary["models_tested"] == 13


def test_prediction_requests(summary):

    assert summary["prediction_requests"] == 26
    assert summary["successful_requests"] == 26


def test_prediction_records(predictions):

    assert len(predictions) == 26
    assert predictions["model"].nunique() == 13

    assert (
        predictions.groupby("model").size() == 2
    ).all()


def test_threshold_consistency(predictions):

    expected = (
        predictions["anomaly_score"]
        > predictions["threshold"]
    ).astype(int)

    assert (
        expected == predictions["predicted_label"]
    ).all()


def test_explanation(summary):

    assert summary["baseline_explanation_passed"]
    assert summary["experimental_explanation_restricted"]


def test_invalid_model(summary):

    assert summary["invalid_model_rejected"]


def test_model_integrity(summary):

    assert summary["model_artifacts_unchanged"]


def test_deployment_restriction(summary):

    assert summary["approved_for_deployment"] is False
    assert summary["fresh_independent_validation"] is False


def test_frontend_model_selector():

    html = (
        ROOT / "frontend/index.html"
    ).read_text(encoding="utf-8")

    assert 'id="model-select"' in html
    assert 'id="active-model"' in html


def test_frontend_dynamic_scale():

    html = (
        ROOT / "frontend/index.html"
    ).read_text(encoding="utf-8")

    for element in [
        "scale-min",
        "scale-mid",
        "scale-max",
    ]:

        assert f'id="{element}"' in html
