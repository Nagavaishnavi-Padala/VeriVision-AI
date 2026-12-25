
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from src.models.image_predictor import file_hash

from scripts.recover_detection_sensitivity import (
    protected_hashes
)


ROOT = Path(__file__).resolve().parents[1]

METRICS = ROOT / "results/metrics/recovery_v2"

ARTIFACTS = ROOT / "artifacts/recovery_v2"


def read_json(filename):

    with open(
        METRICS / filename,
        encoding="utf-8"
    ) as file:

        return json.load(file)


def comparison():

    return pd.read_csv(
        METRICS / "recovery_comparison.csv"
    )


def test_module17_reproduced():

    summary = read_json("recovery_summary.json")

    assert summary["module17_reproduced"]

    result = summary["module17_recovery"]

    assert result["feature_dimensions"] == 290

    assert np.isclose(
        result["threshold"],
        0.46062639375393594
    )

    assert result["true_negatives"] == 22

    assert result["true_positives"] == 5


def test_authentic_only_protocol():

    summary = read_json("recovery_summary.json")

    assert summary["authentic_only_training"]

    assert summary["authentic_only_calibration"]

    assert not summary["synthetic_data_used_for_training"]

    assert not summary["synthetic_data_used_for_calibration"]

    assert not summary["fresh_test_data_used"]


def test_candidate_count():

    summary = read_json("recovery_summary.json")

    assert summary["trained_candidates"] == 12

    assert summary["calibration_policies"] == 2

    assert len(summary["recovery_candidate_checksums"]) == 12


def test_evaluation_completeness():

    df = comparison()

    assert len(df) == 96

    groups = df.groupby(
        ["dataset", "condition"]
    ).size()

    assert len(groups) == 4

    assert (groups == 24).all()

    assert not df.duplicated([
        "dataset",
        "condition",
        "model",
        "calibration"
    ]).any()


def test_confusion_matrix_consistency():

    df = comparison()

    total = (
        df["true_positives"]
        + df["true_negatives"]
        + df["false_positives"]
        + df["false_negatives"]
    )

    assert (total == df["images"]).all()

    expected = (
        df["true_positives"]
        + df["true_negatives"]
    ) / total

    assert np.allclose(
        df["accuracy"],
        expected
    )


def test_metric_ranges():

    df = comparison()

    columns = [
        "accuracy",
        "balanced_accuracy",
        "precision",
        "recall",
        "f1_score",
        "roc_auc",
        "false_positive_rate"
    ]

    assert np.isfinite(
        df[columns].to_numpy()
    ).all()

    assert (
        (df[columns] >= 0)
        & (df[columns] <= 1)
    ).all().all()


def test_protected_artifacts():

    summary = read_json("recovery_summary.json")

    assert (
        protected_hashes()
        == summary["protected_artifact_checksums"]
    )


def test_recovery_artifact_checksums():

    summary = read_json("recovery_summary.json")

    for name, expected in summary[
        "recovery_candidate_checksums"
    ].items():

        assert file_hash(
            ARTIFACTS / name
        ) == expected


def test_frozen_candidate():

    selection = read_json("frozen_candidate.json")

    assert selection["primary_candidate"] == (
        "expanded_original__late_fusion"
    )

    assert not selection["approved_for_deployment"]

    assert not selection[
        "independent_validation_completed"
    ]

    for candidate in selection["candidates"].values():

        path = ROOT / candidate["artifact"]

        assert file_hash(path) == candidate["sha256"]

        model = joblib.load(path)

        assert np.isclose(
            model["thresholds"][
                candidate["calibration"]
            ],
            candidate["threshold"]
        )

    for name, digest in selection[
        "source_checksums"
    ].items():

        assert file_hash(ROOT / name) == digest


def test_diagnostic_results():

    df = comparison()

    row = df.loc[
        df["model"].eq(
            "expanded_original__late_fusion"
        )
        & df["calibration"].eq(
            "original_validation"
        )
        & df["dataset"].eq("Diagnostic")
    ].iloc[0]

    assert row["true_negatives"] == 24

    assert row["true_positives"] == 5

    assert np.isclose(row["accuracy"], 0.90625)


def test_whatsapp_results():

    df = pd.read_csv(
        METRICS / "category_comparison.csv"
    )

    row = df.loc[
        df["model"].eq(
            "expanded_original__late_fusion"
        )
        & df["calibration"].eq(
            "original_validation"
        )
        & df["category"].eq(
            "authentic/whatsapp"
        )
    ].iloc[0]

    assert row["images"] == 9

    assert row["correct_predictions"] == 9


def test_dashboard_exists():

    path = (
        ROOT
        / "results/figures/recovery_v2"
        / "recovery_dashboard.png"
    )

    assert path.is_file()

    assert path.stat().st_size > 0
