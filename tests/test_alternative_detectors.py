
import json
from pathlib import Path

import pandas as pd
import pytest


ROOT = Path(__file__).resolve().parents[1]

METRICS = ROOT / "results/metrics/alternative_detectors_v2"

FIGURES = ROOT / "results/figures/alternative_detectors_v2"


def test_alternative_model_count():
    df = pd.read_csv(
        METRICS / "detector_comparison.csv"
    )

    assert len(df) == 12
    assert df["model"].is_unique


def test_algorithm_count():
    df = pd.read_csv(
        METRICS / "detector_comparison.csv"
    )

    assert df["algorithm"].nunique() == 4
    assert df["feature_group"].nunique() == 3


def test_authentic_only_training():
    summary = json.loads(
        (METRICS / "alternative_detectors_summary.json")
        .read_text(encoding="utf-8")
    )

    assert summary["authentic_only_training"] is True
    assert summary["authentic_only_calibration"] is True
    assert summary["synthetic_training_images"] == 0


def test_pilot_comparison_count():
    df = pd.read_csv(
        METRICS / "final_pilot_comparison.csv"
    )

    assert len(df) == 30
    assert df["model"].nunique() == 15

    assert not df.duplicated(
        ["model", "condition"]
    ).any()


def test_metric_ranges():
    df = pd.read_csv(
        METRICS / "final_pilot_comparison.csv"
    )

    for column in [
        "accuracy",
        "balanced_accuracy",
        "recall",
        "false_positive_rate",
        "roc_auc",
    ]:
        assert df[column].between(0, 1).all()


def test_balanced_accuracy_consistency():
    df = pd.read_csv(
        METRICS / "final_pilot_comparison.csv"
    )

    for _, row in df.iterrows():
        expected = (
            row["recall"]
            + 1
            - row["false_positive_rate"]
        ) / 2

        assert row["balanced_accuracy"] == (
            pytest.approx(expected)
        )


def test_model_integrity():
    summary = json.loads(
        (METRICS / "final_assessment.json")
        .read_text(encoding="utf-8")
    )

    assert summary["protected_artifacts_unchanged"] is True
    assert summary["model_retrained"] is False
    assert summary["threshold_retuned"] is False


def test_deployment_restriction():
    summary = json.loads(
        (METRICS / "final_assessment.json")
        .read_text(encoding="utf-8")
    )

    assert summary["approved_for_deployment"] is False
    assert summary["fresh_independent_validation"] is False


def test_dashboards():
    for name in [
        "alternative_detectors_dashboard.png",
        "final_pilot_dashboard.png",
    ]:
        path = FIGURES / name

        assert path.is_file()
        assert path.stat().st_size > 0


def test_documentation():
    assert (
        ROOT / "docs/alternative_detectors.md"
    ).is_file()
