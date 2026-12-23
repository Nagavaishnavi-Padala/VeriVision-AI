import json

from pathlib import Path

import pandas as pd
import pytest


ROOT = Path(__file__).resolve().parents[1]

SPLITS = ROOT / "data/optimization/splits"

METRICS = ROOT / "results/metrics/dataset_expansion"


@pytest.fixture(scope="module")
def manifest():

    return pd.read_csv(
        SPLITS / "expanded_v2_manifest.csv"
    )


@pytest.fixture(scope="module")
def summary():

    with open(
        METRICS / "part2_summary.json",
        encoding="utf-8"
    ) as file:

        return json.load(file)


def test_total_count(manifest, summary):

    assert len(manifest) == summary["total_images"]


def test_authentic_only(manifest):

    assert set(manifest["label"]) == {0}


def test_new_originals(manifest):

    originals = manifest[
        (manifest["source"] == "Open Images")
        & (manifest["augmentation"] == "original")
    ]

    assert len(originals) == 1000


def test_new_original_split(manifest):

    originals = manifest[
        (manifest["source"] == "Open Images")
        & (manifest["augmentation"] == "original")
    ]

    assert (
        originals["split"] == "train"
    ).sum() == 800

    assert (
        originals["split"] == "validation"
    ).sum() == 200


def test_unique_paths(manifest):

    assert manifest["image_path"].is_unique


def test_unique_file_hashes(manifest):

    assert manifest["sha256"].is_unique


def test_unique_pixel_hashes(manifest):

    assert manifest["pixel_sha256"].is_unique


def test_parent_separation(manifest):

    assert manifest.groupby(
        "parent_id"
    )["split"].nunique().max() == 1


def test_split_counts(manifest, summary):

    for split in ["train", "validation"]:

        count = (
            manifest["split"] == split
        ).sum()

        key = "training_images" if split == "train" else "validation_images"

        assert count == summary[key]

        split_df = pd.read_csv(
            SPLITS / f"expanded_v2_{split}.csv"
        )

        assert len(split_df) == count

        assert set(split_df["sha256"]) == set(
            manifest.loc[
                manifest["split"] == split,
                "sha256"
            ]
        )


def test_protected_data_excluded(manifest):

    hashes = set(manifest["sha256"])

    for filename in [
        "clean_test.csv",
        "external_test.csv"
    ]:

        protected = pd.read_csv(
            ROOT / "data/splits" / filename
        )

        assert hashes.isdisjoint(
            set(protected["sha256"])
        )


def test_source_provenance(manifest):

    provenance = pd.read_csv(
        ROOT /
        "data/downloads/openimages/selected_provenance.csv"
    )

    originals = manifest[
        (manifest["source"] == "Open Images")
        & (manifest["augmentation"] == "original")
    ]

    assert len(provenance) == len(originals)

    assert set(provenance["sha256"]) == set(
        originals["sha256"]
    )


def test_final_validation():

    with open(
        METRICS / "part2_validation.json",
        encoding="utf-8"
    ) as file:

        report = json.load(file)

    assert report["unique_file_hashes"]
    assert report["unique_pixel_hashes"]
    assert report["canonical_pixel_hashes"]
    assert report["model_artifacts_unchanged"]
    assert not report["protected_exact_overlap"]
    assert not report["parent_split_leakage"]


def test_dashboard():

    assert (
        ROOT /
        "results/figures/dataset_expansion/"
        "dataset_expansion_part2.png"
    ).is_file()