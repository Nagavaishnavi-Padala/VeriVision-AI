import json
from pathlib import Path

import pandas as pd
import pytest


ROOT = Path(__file__).resolve().parents[1]

METRICS = (
    ROOT / "results" / "metrics"
    / "independent_validation_v2"
)

FIGURES = (
    ROOT / "results" / "figures"
    / "independent_validation_v2"
)

EXPECTED_MODELS = {
    "original_fusion",
    "expanded_original__late_fusion",
    "expanded_original__semantic_only",
}


def test_required_output_files():
    files = [
        "independent_summary.json",
        "independent_comparison.csv",
        "paired_comparison.csv",
        "generator_comparison.csv",
        "target_assessment.json",
    ]

    for filename in files:
        assert (METRICS / filename).is_file()


def test_evaluated_models():
    df = pd.read_csv(
        METRICS / "independent_comparison.csv"
    )

    assert set(df["model"]) == EXPECTED_MODELS


def test_evaluation_conditions():
    df = pd.read_csv(
        METRICS / "independent_comparison.csv"
    )

    assert set(df["condition"]) == {
        "original", "whatsapp"
    }

    assert len(df) == 6

    assert not df.duplicated(
        ["model", "condition"]
    ).any()


def test_metric_ranges():
    df = pd.read_csv(
        METRICS / "independent_comparison.csv"
    )

    columns = [
        "accuracy",
        "balanced_accuracy",
        "recall",
        "false_positive_rate",
        "roc_auc",
    ]

    for column in columns:
        assert df[column].between(0, 1).all()


def test_balanced_accuracy():
    df = pd.read_csv(
        METRICS / "independent_comparison.csv"
    )

    for _, row in df.iterrows():
        expected = (
            row["recall"]
            + 1 - row["false_positive_rate"]
        ) / 2

        assert row["balanced_accuracy"] == (
            pytest.approx(expected)
        )


def test_paired_analysis():
    df = pd.read_csv(
        METRICS / "paired_comparison.csv"
    )

    assert len(df) == 6
    assert set(df["model"]) == EXPECTED_MODELS

    for _, row in df.iterrows():
        total = (
            row["both_correct"]
            + row["both_incorrect"]
            + row["correct_to_incorrect"]
            + row["incorrect_to_correct"]
        )

        assert total == row["pairs"]

        expected_flip_rate = (
            row["correct_to_incorrect"]
            + row["incorrect_to_correct"]
        ) / row["pairs"]

        assert row["prediction_flip_rate"] == (
            pytest.approx(expected_flip_rate)
        )


def test_deployment_assessment():
    with open(
        METRICS / "target_assessment.json",
        encoding="utf-8",
    ) as file:
        assessment = json.load(file)

    assert assessment["approved_for_deployment"] is False
    assert assessment["manual_review_required"] is True
    assert assessment["all_proposed_targets_met"] is False


def test_dashboard_exists():
    dashboard = (
        FIGURES
        / "independent_validation_dashboard.png"
    )

    assert dashboard.is_file()
    assert dashboard.stat().st_size > 0