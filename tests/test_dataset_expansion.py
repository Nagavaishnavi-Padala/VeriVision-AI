
import json
from pathlib import Path

import pandas as pd
import pytest
import yaml

from PIL import Image

from src.preprocessing.augmentation import (
    augment_image
)


ROOT = Path(__file__).resolve().parents[1]

METRICS = ROOT / "results/metrics/dataset_expansion"

SPLITS = ROOT / "data/optimization/splits"


@pytest.fixture
def summary():

    return json.loads(
        (
            METRICS
            / "dataset_expansion_summary.json"
        ).read_text(encoding="utf-8")
    )


@pytest.fixture
def manifest():

    path = SPLITS / "expanded_manifest.csv"

    if not path.exists():

        pytest.skip(
            "Private expanded dataset unavailable"
        )

    return pd.read_csv(path)


@pytest.fixture
def config():

    with open(
        ROOT / "configs/augmentation.yaml",
        encoding="utf-8"
    ) as file:

        return yaml.safe_load(file)[
            "augmentation"
        ]


def test_authentic_only(summary):

    assert summary["authentic_only"] is True


def test_dataset_expanded(summary):

    assert (
        summary["total_images"]
        > summary["total_originals"]
    )


def test_total_image_count(summary):

    assert summary["total_images"] == (
        summary["total_originals"]
        + summary["generated_augmentations"]
    )


def test_split_counts(summary):

    assert summary["total_images"] == (
        summary["training_images"]
        + summary["validation_images"]
    )


def test_no_failed_operations(summary):

    assert summary["failed_operations"] == 0


def test_authentic_labels(manifest):

    assert manifest["label"].eq(0).all()


def test_unique_file_hashes(manifest):

    assert manifest["sha256"].is_unique


def test_unique_pixel_hashes(manifest):

    assert manifest["pixel_sha256"].is_unique


def test_no_parent_split_leakage(manifest):

    counts = manifest.groupby(
        "parent_id"
    )["split"].nunique()

    assert counts.max() == 1


def test_protected_data_excluded(summary):

    assert (
        summary["exact_duplicate_leakage"]
        is False
    )


def test_originals_preserved(summary):

    assert (
        summary["original_images_unchanged"]
        is True
    )


def test_model_not_modified(summary):

    assert summary["model_retrained"] is False

    assert summary["threshold_modified"] is False


@pytest.mark.parametrize(
    "condition",
    [
        "jpeg_compression",
        "social_media_simulation",
        "gaussian_blur",
        "gaussian_noise",
        "resize",
        "brightness",
        "png_conversion"
    ]
)
def test_augmentation(
    tmp_path,
    config,
    condition
):

    source = tmp_path / "original.png"

    Image.new(
        "RGB",
        (320, 240),
        (100, 150, 200)
    ).save(source)

    before = source.read_bytes()

    output, parameters = augment_image(
        source,
        tmp_path / "augmented",
        condition,
        config,
        seed=42
    )

    assert output.exists()

    assert isinstance(parameters, dict)

    with Image.open(output) as image:

        image.verify()

    assert source.read_bytes() == before


def test_dashboard_generated():

    path = (
        ROOT
        / "results/figures/dataset_expansion"
        / "dataset_expansion_dashboard.png"
    )

    assert path.exists()

    assert path.stat().st_size > 0
