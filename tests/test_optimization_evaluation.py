import json

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from scripts.extend_authentic_dataset import (
    file_hash,
    model_snapshot
)

from scripts.evaluate_optimized_models import (
    calculate_metrics
)


ROOT = Path(__file__).resolve().parents[1]

METRICS = (
    ROOT / "results/metrics/optimization_evaluation"
)

ARTIFACTS = (
    ROOT / "artifacts/optimization_evaluation"
)


@pytest.fixture(scope="module")
def comparison():

    return pd.read_csv(

        METRICS / "evaluation_comparison.csv"
    )


@pytest.fixture(scope="module")
def summary():

    with open(

        METRICS / "evaluation_summary.json",

        encoding="utf-8"

    ) as file:

        return json.load(file)


def test_perfect_metrics():

    metrics = calculate_metrics(

        np.array([0, 0, 1, 1]),

        np.array([0.1, 0.2, 0.8, 0.9]),

        0.5
    )

    assert metrics["accuracy"] == 1

    assert metrics["roc_auc"] == 1

    assert metrics["false_positive_rate"] == 0


def test_dataset_counts(summary):

    assert summary["benchmark_images"] == 2000

    assert summary["external_images"] == 700

    assert summary["diagnostic_images"] == 32

    assert summary["controlled_jpeg_images"] == 2000


def test_model_coverage(comparison, summary):

    assert summary["models_evaluated"] == 6

    for _, group in comparison.groupby(

        ["dataset", "condition"]

    ):

        assert group["model"].nunique() == 6

        assert len(group) == 11


def test_confusion_matrix(comparison):

    total = (

        comparison["true_negatives"]

        + comparison["false_positives"]

        + comparison["false_negatives"]

        + comparison["true_positives"]
    )

    assert total.equals(
        comparison["images"]
    )


def test_metric_ranges(comparison):

    for column in [

        "accuracy",

        "balanced_accuracy",

        "precision",

        "recall",

        "f1_score",

        "roc_auc",

        "false_positive_rate"

    ]:

        assert comparison[column].between(
            0, 1
        ).all()


def test_original_benchmark_regression(comparison):

    baseline = comparison[

        (comparison["model"] == "original_fusion")

        & (
            comparison["dataset"]
            == "COCO_Synthbuster"
        )

        & (comparison["condition"] == "original")

    ].iloc[0]

    assert np.isclose(
        baseline["accuracy"],
        0.5925
    )

    assert np.isclose(
        baseline["roc_auc"],
        0.804573,
        atol=1e-6
    )


def test_threshold_policy_auc(comparison):

    for _, group in comparison.groupby(

        [
            "dataset",
            "condition",
            "model"
        ]

    ):

        assert np.allclose(

            group["roc_auc"],

            group["roc_auc"].iloc[0]
        )


def test_prediction_rule():

    df = pd.read_csv(

        ARTIFACTS /
        "evaluation_predictions.csv"
    )

    expected = (

        df["score"] > df["threshold"]

    ).astype(int)

    assert np.array_equal(

        df["prediction"].to_numpy(),

        expected.to_numpy()
    )


def test_artifact_integrity(summary):

    assert summary["original_model_unchanged"]

    assert summary["candidate_models_unchanged"]

    assert not summary["model_retrained"]

    assert not summary["threshold_modified"]

    with open(

        ROOT /
        "results/metrics/optimized_models/"
        "training_summary.json",

        encoding="utf-8"

    ) as file:

        training = json.load(file)

    assert model_snapshot() == training[

        "original_model_checksums"
    ]

    for name, checksum in training[

        "candidate_model_checksums"

    ].items():

        assert file_hash(

            ROOT /
            "artifacts/optimization_v2" /
            f"{name}.joblib"

        ) == checksum


def test_dashboard():

    assert (

        ROOT /

        "results/figures/optimization_evaluation/"

        "evaluation_comparison.png"

    ).is_file()