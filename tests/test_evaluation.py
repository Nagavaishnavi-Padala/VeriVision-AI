import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.utils.evaluation_metrics import (
    calculate_metrics
)


ROOT = Path(__file__).resolve().parents[1]

METRICS = ROOT / "results/metrics/evaluation"


@pytest.fixture(scope="module")
def results():

    with open(
        METRICS / "evaluation_summary.json",
        encoding="utf-8"
    ) as file:

        summary = json.load(file)

    return {
        "summary": summary,
        "comparison": pd.read_csv(
            METRICS / "model_comparison.csv"
        ),
        "predictions": pd.read_csv(
            METRICS / "test_predictions.csv"
        ),
        "generators": pd.read_csv(
            METRICS / "generator_results.csv"
        ),
        "manifest": pd.read_csv(
            ROOT / "data/splits/clean_test.csv"
        )
    }


def test_perfect_predictions():

    result = calculate_metrics(
        [0, 0, 1, 1],
        [0, 0, 1, 1],
        [0.1, 0.2, 0.8, 0.9]
    )

    assert result["accuracy"] == 1

    assert result["roc_auc"] == 1

    assert result["f1_score"] == 1

    assert result["false_positive_rate"] == 0


def test_inverted_predictions():

    result = calculate_metrics(
        [0, 0, 1, 1],
        [1, 1, 0, 0],
        [0.9, 0.8, 0.2, 0.1]
    )

    assert result["accuracy"] == 0

    assert result["roc_auc"] == 0

    assert result["false_positive_rate"] == 1


def test_confusion_matrix_counts():

    result = calculate_metrics(
        [0, 0, 1, 1],
        [0, 1, 0, 1],
        [0.1, 0.9, 0.2, 0.8]
    )

    assert result["true_positives"] == 1

    assert result["true_negatives"] == 1

    assert result["false_positives"] == 1

    assert result["false_negatives"] == 1


def test_model_comparison(results):

    comparison = results["comparison"]

    assert set(comparison["model"]) == {
        "Semantic-only",
        "Forensic-only",
        "Proposed fusion"
    }

    assert comparison["total_images"].eq(2000).all()

    for _, row in comparison.iterrows():

        counts = sum(
            row[key]
            for key in [
                "true_positives",
                "true_negatives",
                "false_positives",
                "false_negatives"
            ]
        )

        assert counts == 2000


def test_prediction_consistency(results):

    for model, group in results[
        "predictions"
    ].groupby("model"):

        assert group["image_path"].tolist() == (
            results["manifest"]["image_path"].tolist()
        )

        np.testing.assert_array_equal(
            group["label"].to_numpy(),
            results["manifest"]["label"].to_numpy()
        )

        row = results["comparison"][
            results["comparison"]["model"] == model
        ].iloc[0]

        expected = (
            group["anomaly_score"].to_numpy()
            > row["threshold"]
        ).astype(int)

        np.testing.assert_array_equal(
            expected,
            group["prediction"].to_numpy()
        )

        metrics = calculate_metrics(
            group["label"],
            group["prediction"],
            group["anomaly_score"]
        )

        for key, value in metrics.items():

            assert np.isclose(
                value,
                row[key]
            )


def test_generator_coverage(results):

    for _, group in results[
        "generators"
    ].groupby("model"):

        assert len(group) == 9

        assert group["total_images"].sum() == 1000

        assert (
            group["detected_images"]
            + group["missed_images"]
        ).eq(group["total_images"]).all()


def test_format_diagnostic(results):

    distribution = pd.read_csv(
        METRICS / "format_distribution.csv",
        index_col=0
    )

    assert distribution.to_numpy().sum() == 2000

    expected_correct = (
        distribution.loc[0].sum()
        - distribution.loc[0].get("PNG", 0)
        + distribution.loc[1].get("PNG", 0)
    )

    diagnostic = results["summary"][
        "format_only_diagnostic"
    ]

    assert np.isclose(
        diagnostic["accuracy"],
        expected_correct / 2000
    )


def test_controlled_jpeg_evaluation(results):

    with open(
        METRICS / "controlled_jpeg_summary.json",
        encoding="utf-8"
    ) as file:

        summary = json.load(file)

    predictions = pd.read_csv(
        METRICS / "controlled_jpeg_predictions.csv"
    )

    assert len(predictions) == 2000

    assert predictions["image_path"].tolist() == (
        results["manifest"]["image_path"].tolist()
    )

    assert summary["model_retrained"] is False

    expected = (
        predictions["anomaly_score"]
        > summary["threshold"]
    ).astype(int)

    np.testing.assert_array_equal(
        expected,
        predictions["prediction"]
    )

    metrics = calculate_metrics(
        predictions["label"],
        predictions["prediction"],
        predictions["anomaly_score"]
    )

    for key, value in metrics.items():

        assert np.isclose(
            value,
            summary[key]
        )


def test_original_model_unchanged(results):

    with open(
        ROOT
        / "artifacts/anomaly/isolation_forest.joblib",
        "rb"
    ) as file:

        actual_hash = hashlib.file_digest(
            file,
            "sha256"
        ).hexdigest()

    with open(
        ROOT / "results/metrics/anomaly_summary.json",
        encoding="utf-8"
    ) as file:

        training = json.load(file)

    assert actual_hash == training["model_sha256"]

    assert actual_hash == results[
        "summary"
    ]["model_sha256"]

    assert results["summary"][
        "test_threshold_tuning"
    ] is False