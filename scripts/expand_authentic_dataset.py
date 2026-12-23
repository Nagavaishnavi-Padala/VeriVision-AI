
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from PIL import Image, ImageOps

from tqdm import tqdm

from src.preprocessing.augmentation import (
    augment_image
)

from src.models.image_predictor import (
    validate_input_image
)


ROOT = Path(__file__).resolve().parents[1]

OPT = ROOT / "data/optimization"

AUGMENTED = OPT / "augmented"

SPLITS = OPT / "splits"

ADDITIONAL = OPT / "authentic/additional"

METRICS = ROOT / "results/metrics/dataset_expansion"

PRIVATE = ROOT / "artifacts/dataset_expansion"

EXTENSIONS = {
    ".jpg", ".jpeg", ".png", ".webp"
}


def file_hash(path):

    with open(path, "rb") as file:

        return hashlib.file_digest(
            file,
            "sha256"
        ).hexdigest()


def pixel_hash(path):

    with Image.open(path) as image:

        image = ImageOps.exif_transpose(
            image
        ).convert("RGB")

        digest = hashlib.sha256()

        digest.update(
            str(image.size).encode()
        )

        digest.update(image.tobytes())

        return digest.hexdigest()


def relative_path(path):

    return path.relative_to(ROOT).as_posix()


def load_config():

    with open(
        ROOT / "configs/augmentation.yaml",
        encoding="utf-8"
    ) as file:

        return yaml.safe_load(file)[
            "augmentation"
        ]


def load_existing_sources():

    frames = []

    for split in ["train", "validation"]:

        frame = pd.read_csv(
            ROOT / "data/splits"
            / f"clean_{split}.csv"
        )

        if not frame["label"].eq(0).all():

            raise RuntimeError(
                "Non-authentic training image found"
            )

        frame["split"] = split

        frames.append(frame)

    return pd.concat(
        frames,
        ignore_index=True
    )


def collect_protected_hashes():

    hashes = set()
    pixels = set()

    for filename in [
        "clean_test.csv",
        "external_test.csv"
    ]:

        path = ROOT / "data/splits" / filename

        if not path.exists():

            continue

        frame = pd.read_csv(path)

        for row in tqdm(
            frame.itertuples(),
            total=len(frame),
            desc=f"Protecting {filename}"
        ):

            image_path = ROOT / row.image_path

            if not image_path.is_file():

                raise FileNotFoundError(
                    image_path
                )

            hashes.add(file_hash(image_path))

            pixels.add(pixel_hash(image_path))

    diagnostic = ROOT / "data/diagnostic"

    for path in diagnostic.rglob("*"):

        if (
            path.is_file()
            and path.suffix.lower() in EXTENSIONS
        ):

            hashes.add(file_hash(path))

            pixels.add(pixel_hash(path))

    return hashes, pixels


def main():

    print("=" * 65)
    print("VERIVISION AI - AUTHENTIC DATASET EXPANSION")
    print("=" * 65)

    for directory in [
        AUGMENTED,
        SPLITS,
        ADDITIONAL,
        METRICS,
        PRIVATE
    ]:

        directory.mkdir(
            parents=True,
            exist_ok=True
        )

    config = load_config()

    seed = config["random_seed"]

    rng = np.random.default_rng(seed)

    existing = load_existing_sources()

    protected_hashes, protected_pixels = (
        collect_protected_hashes()
    )

    seen_hashes = set(protected_hashes)

    seen_pixels = set(protected_pixels)

    sources = []

    errors = []

    rejected = []

    # Preserve the existing dataset splits.

    for row in tqdm(
        existing.itertuples(),
        total=len(existing),
        desc="Validating existing originals"
    ):

        path = ROOT / row.image_path

        validate_input_image(path)

        digest = file_hash(path)

        pixels = pixel_hash(path)

        if digest != str(row.sha256):

            raise RuntimeError(
                "Original dataset checksum changed"
            )

        if (
            digest in seen_hashes
            or pixels in seen_pixels
        ):

            rejected.append({
                "image_path": row.image_path,
                "reason": "duplicate_or_protected"
            })

            continue

        seen_hashes.add(digest)

        seen_pixels.add(pixels)

        sources.append({
            "image_path": row.image_path,
            "label": 0,
            "source": str(row.source),
            "generator": "camera_or_real_source",
            "sha256": digest,
            "pixel_sha256": pixels,
            "split": row.split,
            "parent_id": digest,
            "augmentation": "original"
        })

    # Optional additional authentic photographs.

    candidates = sorted(
        path for path in ADDITIONAL.rglob("*")
        if path.is_file()
        and path.suffix.lower() in EXTENSIONS
    )

    additional = []

    for path in tqdm(
        candidates,
        desc="Validating additional photographs"
    ):

        try:

            validate_input_image(path)

            digest = file_hash(path)

            pixels = pixel_hash(path)

            if (
                digest in seen_hashes
                or pixels in seen_pixels
            ):

                rejected.append({
                    "image_path": relative_path(path),
                    "reason": "duplicate_or_protected"
                })

                continue

            seen_hashes.add(digest)

            seen_pixels.add(pixels)

            additional.append({
                "image_path": relative_path(path),
                "label": 0,
                "source": "additional_authentic",
                "generator": "camera_or_real_source",
                "sha256": digest,
                "pixel_sha256": pixels,
                "parent_id": digest,
                "augmentation": "original"
            })

        except Exception as error:

            errors.append({
                "image_path": relative_path(path),
                "error": str(error)
            })

    # Assign additional originals to splits
    # before generating any transformations.

    order = rng.permutation(len(additional))

    validation_count = round(
        len(additional)
        * config["additional_validation_fraction"]
    )

    validation_indices = set(
        order[:validation_count].tolist()
    )

    for index, record in enumerate(additional):

        record["split"] = (
            "validation"
            if index in validation_indices
            else "train"
        )

        sources.append(record)

    conditions = list(config["weights"])

    probabilities = np.asarray(
        list(config["weights"].values()),
        dtype=float
    )

    probabilities /= probabilities.sum()

    records = list(sources)

    generated = 0

    for record in tqdm(
        sources,
        desc="Generating augmented photographs"
    ):

        source = ROOT / record["image_path"]

        selected = rng.choice(
            conditions,
            size=config["variants_per_image"],
            replace=False,
            p=probabilities
        )

        for variant, condition in enumerate(
            selected, 1
        ):

            condition = str(condition)

            destination = (
                AUGMENTED
                / record["split"]
                / (
                    record["parent_id"]
                    + f"_{variant}_{condition}"
                )
            )

            try:

                path, parameters = augment_image(
                    source,
                    destination,
                    condition,
                    config,
                    seed=int(
                        rng.integers(
                            0, 2**31 - 1
                        )
                    )
                )

                validate_input_image(path)

                digest = file_hash(path)

                pixels = pixel_hash(path)

                if (
                    digest in seen_hashes
                    or pixels in seen_pixels
                ):

                    rejected.append({
                        "image_path": relative_path(path),
                        "reason": "duplicate_augmentation"
                    })

                    path.unlink()

                    continue

                seen_hashes.add(digest)

                seen_pixels.add(pixels)

                records.append({
                    "image_path": relative_path(path),
                    "label": 0,
                    "source": record["source"],
                    "generator": "camera_or_real_source",
                    "sha256": digest,
                    "pixel_sha256": pixels,
                    "split": record["split"],
                    "parent_id": record["parent_id"],
                    "augmentation": condition,
                    "parameters": json.dumps(
                        parameters
                    )
                })

                generated += 1

            except Exception as error:

                errors.append({
                    "parent_id": record["parent_id"],
                    "condition": condition,
                    "error": str(error)
                })

    manifest = pd.DataFrame(records)

    assert manifest["label"].eq(0).all()

    assert manifest["sha256"].is_unique

    assert manifest["pixel_sha256"].is_unique

    # Every original and its augmented versions
    # must belong to exactly one split.

    split_counts = manifest.groupby(
        "parent_id"
    )["split"].nunique()

    assert split_counts.max() == 1

    assert not set(
        manifest["sha256"]
    ).intersection(protected_hashes)

    assert not set(
        manifest["pixel_sha256"]
    ).intersection(protected_pixels)

    for record in sources:

        assert file_hash(
            ROOT / record["image_path"]
        ) == record["sha256"]

    manifest.to_csv(
        SPLITS / "expanded_manifest.csv",
        index=False
    )

    for split in ["train", "validation"]:

        manifest[
            manifest["split"] == split
        ].to_csv(
            SPLITS / f"expanded_{split}.csv",
            index=False
        )

    counts = (
        manifest.groupby(
            ["split", "augmentation"]
        )
        .size()
        .reset_index(name="images")
    )

    counts.to_csv(
        METRICS / "augmentation_distribution.csv",
        index=False
    )

    summary = {
        "module": 18,
        "existing_originals": (
            len(sources) - len(additional)
        ),
        "additional_originals": len(additional),
        "total_originals": len(sources),
        "attempted_augmentations": (
            len(sources)
            * config["variants_per_image"]
        ),
        "generated_augmentations": generated,
        "total_images": len(manifest),
        "training_images": int(
            manifest["split"].eq("train").sum()
        ),
        "validation_images": int(
            manifest["split"].eq(
                "validation"
            ).sum()
        ),
        "rejected_images": len(rejected),
        "failed_operations": len(errors),
        "authentic_only": True,
        "parent_split_leakage": False,
        "exact_duplicate_leakage": False,
        "original_images_unchanged": True,
        "model_retrained": False,
        "threshold_modified": False
    }

    for filename, content in [
        ("rejected_images.json", rejected),
        ("augmentation_errors.json", errors)
    ]:

        with open(
            PRIVATE / filename,
            "w",
            encoding="utf-8"
        ) as file:

            json.dump(content, file, indent=4)

    with open(
        METRICS / "dataset_expansion_summary.json",
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(summary, file, indent=4)

    print("\nDATASET EXPANSION SUMMARY")

    print(json.dumps(summary, indent=4))

    print("\nAUGMENTATION DISTRIBUTION")

    print(counts.to_string(index=False))

    print("\nDATASET EXPANSION COMPLETED")


if __name__ == "__main__":
    main()
