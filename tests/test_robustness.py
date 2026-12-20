import json
import hashlib

from pathlib import Path

import pandas as pd
import numpy as np

from PIL import Image

from src.preprocessing.robustness_transforms import (
    CONDITIONS,
    transform_image
)


ROOT = Path(__file__).resolve().parents[1]

RESULTS = ROOT / "results/metrics/robustness"


def file_hash(path):

    return hashlib.sha256(
        path.read_bytes()
    ).hexdigest()


def test_external_dataset_size():

    df = pd.read_csv(
        RESULTS / "external_manifest.csv"
    )

    assert len(df) == 700
    assert (df["label"] == 0).sum() == 350
    assert (df["label"] == 1).sum() == 350


def test_external_generator_coverage():

    df = pd.read_csv(
        RESULTS / "external_manifest.csv"
    )

    counts = df[
        df["label"] == 1
    ]["generator"].value_counts()

    assert len(counts) == 7
    assert (counts == 50).all()

    assert set(counts.index) == {
        "ADM",
        "BigGAN",
        "GLIDE",
        "Midjourney",
        "SD15",
        "VQDM",
        "Wukong",
    }


def test_external_independence():

    external = pd.read_csv(
        RESULTS / "external_manifest.csv"
    )

    original = pd.read_csv(
        ROOT / "data/splits/clean_manifest.csv"
    )

    assert external["sha256"].is_unique

    assert set(
        external["sha256"]
    ).isdisjoint(original["sha256"])


def test_external_predictions():

    df = pd.read_csv(
    RESULTS / "external_predictions.csv"
    )

    assert len(df) == 1400

    assert set(df["condition"]) == {
        "original",
        "jpeg_95"
    }

    assert np.isfinite(
        df["anomaly_score"]
    ).all()

    assert (
        df["prediction"] ==
        (
            df["anomaly_score"] >
            df["threshold"]
        ).astype(int)
    ).all()


def test_robustness_sample():

    df = pd.read_csv(
        RESULTS / "robustness_manifest.csv"
    )

    assert len(df) == 180

    assert (df["label"] == 0).sum() == 90
    assert (df["label"] == 1).sum() == 90

    assert df["sha256"].is_unique

    assert set(df["split"]) == {"test"}


def test_robustness_conditions():

    df = pd.read_csv(
        RESULTS / "robustness_predictions.csv"
    )

    assert set(df["condition"]) == set(
        CONDITIONS
    )

    assert len(df) == 1260


def test_paired_samples():

    df = pd.read_csv(
        RESULTS / "robustness_predictions.csv"
    )

    reference = set(
        df[
            df["condition"] == "original"
        ]["sha256"]
    )

    for condition, group in df.groupby(
        "condition"
    ):

        assert len(group) == 180

        assert group["sha256"].is_unique

        assert set(
            group["sha256"]
        ) == reference


def test_transform_dimensions(tmp_path):

    source = tmp_path / "source.png"

    Image.new(
        "RGB",
        (256, 192),
        color=(50, 100, 150)
    ).save(source)

    for condition in CONDITIONS:

        path = transform_image(
            source,
            tmp_path / condition,
            condition
        )

        with Image.open(path) as image:

            assert image.size == (256, 192)


def test_noise_reproducibility(tmp_path):

    source = tmp_path / "source.png"

    Image.new(
        "RGB",
        (128, 128),
        "gray"
    ).save(source)

    first = transform_image(
        source,
        tmp_path / "noise1",
        "gaussian_noise",
        seed=42
    )

    second = transform_image(
        source,
        tmp_path / "noise2",
        "gaussian_noise",
        seed=42
    )

    assert file_hash(first) == file_hash(second)


def test_original_image_preserved(tmp_path):

    source = tmp_path / "source.png"

    Image.new(
        "RGB",
        (128, 128),
        "gray"
    ).save(source)

    before = file_hash(source)

    for condition in CONDITIONS:

        transform_image(
            source,
            tmp_path / condition,
            condition
        )

    assert before == file_hash(source)


def test_frozen_model_integrity():

    summary = json.loads(
        (
            ROOT /
            "results/metrics/anomaly_summary.json"
        ).read_text(encoding="utf-8")
    )

    assert file_hash(
        ROOT /
        "artifacts/anomaly/isolation_forest.joblib"
    ) == summary["model_sha256"]

    assert file_hash(
        ROOT /
        "artifacts/fusion/fusion_pipeline.joblib"
    ) == summary["fusion_pipeline_sha256"]

    for name in [
        "external_evaluation_summary.json",
        "robustness_summary.json"
    ]:

        result = json.loads(
            (RESULTS / name).read_text(
                encoding="utf-8"
            )
        )

        assert result["threshold"] == summary["threshold"]

        assert result["model_retrained"] is False

        assert result["threshold_retuned"] is False