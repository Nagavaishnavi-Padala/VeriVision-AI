import json

import pandas as pd
from tqdm import tqdm

from scripts.extend_authentic_dataset import (
    ROOT,
    SPLITS,
    METRICS,
    FORMATS,
    fingerprints,
    model_snapshot
)


def main():

    print("=" * 65)
    print("VERIVISION AI - FINAL DATASET VALIDATION")
    print("=" * 65)

    before = model_snapshot()

    manifest = pd.read_csv(
        SPLITS / "expanded_v2_manifest.csv"
    )

    protected = []

    for filename in [
        "clean_test.csv",
        "external_test.csv"
    ]:

        df = pd.read_csv(
            ROOT / "data/splits" / filename
        )

        protected.extend(
            ROOT / path
            for path in df["image_path"]
        )

    protected.extend(
        path
        for path in (ROOT / "data/diagnostic").rglob("*")
        if path.is_file()
        and path.suffix.lower() in FORMATS
    )

    protected_files = set()
    protected_pixels = set()

    for path in tqdm(
        protected,
        desc="Checking protected images"
    ):

        checksum, pixel, _ = fingerprints(path)

        protected_files.add(checksum)
        protected_pixels.add(pixel)

    file_hashes = set()
    pixel_hashes = set()

    canonical_pixels = []

    for row in tqdm(
        manifest.itertuples(index=False),
        total=len(manifest),
        desc="Validating expanded dataset"
    ):

        path = ROOT / row.image_path

        checksum, pixel, _ = fingerprints(path)

        if checksum != row.sha256:

            raise RuntimeError(
                f"Image checksum mismatch: {path}"
            )

        if checksum in protected_files:
            raise RuntimeError("Protected file overlap")

        if pixel in protected_pixels:
            raise RuntimeError("Protected pixel overlap")

        if checksum in file_hashes:
            raise RuntimeError("Duplicate file")

        if pixel in pixel_hashes:
            raise RuntimeError("Duplicate pixels")

        file_hashes.add(checksum)
        pixel_hashes.add(pixel)

        canonical_pixels.append(pixel)

    manifest["pixel_sha256"] = canonical_pixels

    assert set(manifest["label"]) == {0}

    assert manifest["image_path"].is_unique

    assert manifest.groupby(
        "parent_id"
    )["split"].nunique().max() == 1

    originals = manifest[
        manifest["augmentation"] == "original"
    ]

    assert originals["parent_id"].is_unique

    assert set(originals["parent_id"]) == set(
        manifest["parent_id"]
    )

    assert before == model_snapshot()

    manifest.to_csv(
        SPLITS / "expanded_v2_manifest.csv",
        index=False
    )

    for split in ["train", "validation"]:

        manifest[
            manifest["split"] == split
        ].to_csv(
            SPLITS / f"expanded_v2_{split}.csv",
            index=False
        )

    summary = {
        "total_images": len(manifest),
        "original_images": len(originals),
        "augmented_images": len(manifest) - len(originals),
        "protected_images_checked": len(protected),
        "authentic_only": True,
        "unique_file_hashes": True,
        "unique_pixel_hashes": True,
        "canonical_pixel_hashes": True,
        "protected_exact_overlap": False,
        "parent_split_leakage": False,
        "model_artifacts_unchanged": True
    }

    with open(
        METRICS / "part2_validation.json",
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(summary, file, indent=4)

    print(json.dumps(summary, indent=4))

    print("FINAL DATASET VALIDATION SUCCESSFUL")


if __name__ == "__main__":
    main()