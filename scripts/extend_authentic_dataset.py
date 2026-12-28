import hashlib
import json
import random
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import yaml

from PIL import Image, ImageOps
from tqdm import tqdm

from src.preprocessing.augmentation import augment_image


ROOT = Path(__file__).resolve().parents[1]

SPLITS = ROOT / "data/optimization/splits"

METRICS = ROOT / "results/metrics/dataset_expansion"

NEW_IMAGES = (
    ROOT / "data/optimization/authentic/additional/openimages"
)

AUGMENTED = (
    ROOT / "data/optimization/augmented/openimages"
)

TARGET = 1000
PHASH_THRESHOLD = 4

FORMATS = {".jpg", ".jpeg", ".png", ".webp"}

MODEL_FILES = [
    ROOT / "artifacts/anomaly/isolation_forest.joblib",
    ROOT / "artifacts/anomaly/threshold.json",
    ROOT / "artifacts/fusion/fusion_pipeline.joblib"
]


def file_hash(path):

    with open(path, "rb") as file:

        return hashlib.file_digest(
            file,
            "sha256"
        ).hexdigest()


def fingerprints(path):

    checksum = file_hash(path)

    with Image.open(path) as original:

        image = ImageOps.exif_transpose(
            original
        ).convert("RGB")

        pixel_hash = hashlib.sha256(
            str(image.size).encode() +
            image.tobytes()
        ).hexdigest()

        grayscale = np.asarray(
            image.convert("L").resize(
                (32, 32),
                Image.Resampling.LANCZOS
            ),
            dtype=np.float32
        )

    coefficients = cv2.dct(
        grayscale
    )[:8, :8].flatten()[1:]

    bits = coefficients > np.median(coefficients)

    perceptual_hash = 0

    for bit in bits:

        perceptual_hash = (
            perceptual_hash << 1
        ) | int(bit)

    return checksum, pixel_hash, perceptual_hash


def near_duplicate(value, existing):

    return any(
        (value ^ other).bit_count() <= PHASH_THRESHOLD
        for other in existing
    )


def relative(path):

    return Path(path).relative_to(ROOT).as_posix()


def model_snapshot():

    return {
        path.name: file_hash(path)
        for path in MODEL_FILES
    }


def main():

    print("=" * 65)
    print("VERIVISION AI - DATASET EXPANSION PART 2")
    print("=" * 65)

    METRICS.mkdir(parents=True, exist_ok=True)

    models_before = model_snapshot()

    baseline = pd.read_csv(
        SPLITS / "expanded_manifest.csv",
        dtype=str,
        keep_default_na=False
    )

    assert set(baseline["label"]) == {"0"}

    assert set(baseline["split"]) == {
        "train", "validation"
    }

    seen_files = set()
    seen_pixels = set()
    protected_phashes = []

    protected = []

    for name in ["clean_test.csv", "external_test.csv"]:

        df = pd.read_csv(
            ROOT / "data/splits" / name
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

    for path in tqdm(
        protected,
        desc="Fingerprinting protected data"
    ):

        checksum, pixel, phash = fingerprints(path)

        seen_files.add(checksum)
        seen_pixels.add(pixel)
        protected_phashes.append(phash)

    retained = []

    parent_hashes = []
    validation_hashes = []

    rejected_parents = 0

    # Process validation first.
    # If a training parent overlaps validation,
    # exclude that training parent and its variants.

    for split in ["validation", "train"]:

        subset = baseline[
            baseline["split"] == split
        ]

        groups = list(
            subset.groupby("parent_id", sort=True)
        )

        for parent_id, group in tqdm(
            groups,
            desc=f"Screening existing {split} parents"
        ):

            originals = group[
                group["augmentation"] == "original"
            ]

            if len(originals) != 1:
                raise RuntimeError(
                    "Invalid parent structure"
                )

            original_path = originals.iloc[0]["image_path"]

            group_files = set()
            group_pixels = set()

            parent_phash = None
            conflict = False

            for row in group.itertuples(index=False):

                path = ROOT / row.image_path

                checksum, pixel, phash = fingerprints(path)

                if checksum != row.sha256:
                    raise RuntimeError(
                        f"Existing image changed: {path}"
                    )

                if (
                    checksum in seen_files
                    or pixel in seen_pixels
                    or checksum in group_files
                    or pixel in group_pixels
                ):

                    conflict = True
                    break

                group_files.add(checksum)
                group_pixels.add(pixel)

                if row.image_path == original_path:
                    parent_phash = phash

            if not conflict:

                reference = protected_phashes

                if split == "train":
                    reference = (
                        protected_phashes + validation_hashes
                    )

                conflict = near_duplicate(
                    parent_phash,
                    reference
                )

            if conflict:

                rejected_parents += 1
                continue

            retained.extend(group.to_dict("records"))

            seen_files.update(group_files)
            seen_pixels.update(group_pixels)

            parent_hashes.append(parent_phash)

            if split == "validation":
                validation_hashes.append(parent_phash)

    retained_count = len(retained)

    # Select new authentic candidates.

    metadata = pd.read_csv(
        ROOT /
        "data/downloads/openimages/downloaded_metadata.csv",
        dtype=str
    )

    accepted = []
    rejected_candidates = 0

    for item in tqdm(
        metadata.to_dict("records"),
        desc="Screening Open Images candidates"
    ):

        if len(accepted) == TARGET:
            break

        path = NEW_IMAGES / f'{item["ImageID"]}.jpg'

        checksum, pixel, phash = fingerprints(path)

        if (
            checksum in seen_files
            or pixel in seen_pixels
            or near_duplicate(
                phash,
                protected_phashes + parent_hashes
            )
        ):

            rejected_candidates += 1
            continue

        accepted.append(
            (path, checksum, pixel, item)
        )

        seen_files.add(checksum)
        seen_pixels.add(pixel)
        parent_hashes.append(phash)

    if len(accepted) < TARGET:

        raise RuntimeError(
            f"Only {len(accepted)} eligible images. "
            "Download additional candidates first."
        )

    # Assign parent splits before augmentation.

    rng = random.Random(42)

    rng.shuffle(accepted)

    with open(
        ROOT / "configs/augmentation.yaml",
        encoding="utf-8"
    ) as file:

        config = yaml.safe_load(file)["augmentation"]

    conditions = list(config["weights"])

    weights = [
        config["weights"][condition]
        for condition in conditions
    ]

    generated = 0
    duplicate_augmentations = 0

    provenance = []

    for index, item in enumerate(
        tqdm(accepted, desc="Expanding new photographs")
    ):

        source, checksum, pixel, metadata_row = item

        split = "train" if index < 800 else "validation"

        parent = {
            "image_path": relative(source),
            "label": 0,
            "source": "Open Images",
            "generator": "camera_or_real_source",
            "sha256": checksum,
            "pixel_sha256": pixel,
            "split": split,
            "parent_id": checksum,
            "augmentation": "original",
            "parameters": "{}"
        }

        retained.append(parent)

        provenance.append({
            **metadata_row,
            "image_path": relative(source),
            "split": split,
            "sha256": checksum
        })

        directory = AUGMENTED / split

        directory.mkdir(
            parents=True,
            exist_ok=True
        )

        for variant in range(2):

            condition = rng.choices(
                conditions,
                weights=weights,
                k=1
            )[0]

            destination = (
                directory /
                f"{checksum}_{variant}_{condition}.png"
            )

            output, parameters = augment_image(
                source,
                destination,
                condition,
                config,
                seed=42 + index * 2 + variant
            )

            output = Path(output)

            new_hash, new_pixel, _ = fingerprints(output)

            if (
                new_hash in seen_files
                or new_pixel in seen_pixels
            ):

                duplicate_augmentations += 1
                continue

            seen_files.add(new_hash)
            seen_pixels.add(new_pixel)

            retained.append({
                **parent,
                "image_path": relative(output),
                "sha256": new_hash,
                "pixel_sha256": new_pixel,
                "augmentation": condition,
                "parameters": json.dumps(
                    parameters,
                    default=str
                )
            })

            generated += 1

        if file_hash(source) != checksum:
            raise RuntimeError(
                "Original Open Images file was modified"
            )

    # Retain the original Part 1 manifests.

    manifest = pd.DataFrame(retained)

    if not manifest["sha256"].is_unique:
        raise RuntimeError("Duplicate file hashes")

    if not manifest["image_path"].is_unique:
        raise RuntimeError("Duplicate image paths")

    if manifest.groupby(
        "parent_id"
    )["split"].nunique().max() != 1:

        raise RuntimeError("Parent split leakage")

    if models_before != model_snapshot():

        raise RuntimeError(
            "Original model artifacts changed"
        )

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

    pd.DataFrame(provenance).to_csv(
        ROOT / "data/downloads/openimages/selected_provenance.csv",
        index=False
    )

    distribution = (
        manifest.groupby(
            ["split", "source", "augmentation"]
        )
        .size()
        .reset_index(name="images")
    )

    distribution.to_csv(
        METRICS / "part2_distribution.csv",
        index=False
    )

    summary = {
        "module": "18 Part 2",
        "part1_images": len(baseline),
        "part1_images_retained": retained_count,
        "excluded_existing_parents": rejected_parents,
        "new_originals": len(accepted),
        "new_training_originals": 800,
        "new_validation_originals": 200,
        "new_augmentations": generated,
        "rejected_candidates": rejected_candidates,
        "duplicate_augmentations": duplicate_augmentations,
        "total_images": len(manifest),
        "training_images": int(
            (manifest["split"] == "train").sum()
        ),
        "validation_images": int(
            (manifest["split"] == "validation").sum()
        ),
        "protected_images_checked": len(protected),
        "phash_threshold": PHASH_THRESHOLD,
        "model_artifacts_unchanged": True,
        "parent_split_leakage": False,
        "model_retrained": False
    }

    with open(
        METRICS / "part2_summary.json",
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(summary, file, indent=4)

    print("\nDATASET EXPANSION SUMMARY")
    print(json.dumps(summary, indent=4))

    print("\nDATASET EXPANSION PART 2 SUCCESSFUL")


if __name__ == "__main__":
    main()