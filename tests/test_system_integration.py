import json
import math
import hashlib

from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parents[1]

REPORT_PATH = (
    ROOT /
    "results/metrics/integration/"
    "integration_summary.json"
)


@pytest.fixture(scope="module")
def report():

    assert REPORT_PATH.exists()

    return json.loads(
        REPORT_PATH.read_text(
            encoding="utf-8"
        )
    )


def test_all_integration_checks(report):

    assert report["all_checks_passed"] is True

    assert len(report["checks"]) == 9

    assert all(
        report["checks"].values()
    )


def test_sample_coverage(report):

    samples = report[
        "prediction_consistency"
    ]

    assert len(samples) == 10

    assert sum(
        row["ground_truth"] == 0
        for row in samples
    ) == 5

    assert sum(
        row["ground_truth"] == 1
        for row in samples
    ) == 5


def test_direct_api_consistency(report):

    for row in report[
        "prediction_consistency"
    ]:

        assert row["consistent"] is True

        assert math.isclose(
            row["direct_score"],
            row["api_score"],
            rel_tol=1e-5,
            abs_tol=1e-6
        )


def test_prediction_threshold_consistency(report):

    threshold = report["threshold"]

    for row in report[
        "prediction_consistency"
    ]:

        assert row["prediction_label"] == int(
            row["api_score"] > threshold
        )


def test_supported_image_formats(report):

    formats = {
        row["format"]
        for row in report["format_tests"]
    }

    assert formats == {
        "JPEG",
        "PNG",
        "WEBP"
    }

    assert all(
        row["status"] == "passed"
        for row in report["format_tests"]
    )


def test_invalid_input_responses(report):

    assert len(report["error_tests"]) == 5

    for row in report["error_tests"]:

        assert row["actual_status"] == (
            row["expected_status"]
        )

        assert row["passed"] is True


def test_performance_measurements(report):

    performance = report["performance"]

    assert performance["sample_count"] == 10

    assert (
        performance["mean_prediction_seconds"]
        > 0
    )

    assert (
        performance["minimum_prediction_seconds"]
        <= performance["mean_prediction_seconds"]
        <= performance["maximum_prediction_seconds"]
    )

    assert performance["explanation_seconds"] > 0


def test_resource_measurements(report):

    for stage in [
        "before_loading",
        "after_loading",
        "after_inference",
    ]:

        resources = report["resources"][stage]

        assert resources["process_ram_mb"] > 0

        assert (
            0 <= resources["system_ram_percent"] <= 100
        )

        assert (
            0 <= resources["system_cpu_percent"] <= 100
        )


def test_frozen_model_artifacts(report):

    integrity = report["artifact_integrity"]

    assert integrity["unchanged"] is True

    assert integrity["before"] == integrity["after"]

    assert report["model_retrained"] is False

    for relative_path, expected_hash in (
        integrity["after"].items()
    ):

        path = ROOT / relative_path

        digest = hashlib.sha256()

        with path.open("rb") as file:

            for chunk in iter(
                lambda: file.read(1024 * 1024),
                b""
            ):

                digest.update(chunk)

        assert digest.hexdigest() == expected_hash


def test_integration_dashboard():

    path = (
        ROOT /
        "results/figures/integration/"
        "integration_dashboard.png"
    )

    assert path.exists()

    with path.open("rb") as file:

        assert file.read(8) == (
            b"\x89PNG\r\n\x1a\n"
        )