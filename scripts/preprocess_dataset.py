import csv
import json
from pathlib import Path
from collections import Counter

import yaml
from tqdm import tqdm

from src.preprocessing.image_processor import (
    inspect_image,
    calculate_file_hash,
    hamming_distance
)


ROOT = Path(__file__).resolve().parents[1]

with open(
    ROOT / "configs/preprocessing.yaml",
    encoding="utf-8"
) as file:

    config = yaml.safe_load(file)["preprocessing"]


def write_csv(path, records, fields):

    path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    with open(
        path,
        "w",
        newline="",
        encoding="utf-8"
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=fields
        )

        writer.writeheader()
        writer.writerows(records)


def main():

    manifest_path = ROOT / config["input_manifest"]

    with open(
        manifest_path,
        encoding="utf-8"
    ) as file:

        reader = csv.DictReader(file)

        fields = reader.fieldnames
        records = list(reader)

    print("=" * 60)
    print("VERIVISION AI - IMAGE PREPROCESSING")
    print("=" * 60)

    print(f"Input images: {len(records)}")

    # Preserve held-out images when resolving overlaps.
    # Priority: test, validation, training.

    priority = {
        "test": 0,
        "validation": 1,
        "train": 2
    }

    ordered_records = sorted(
        records,
        key=lambda record: (
            priority[record["split"]],
            record["image_path"]
        )
    )

    kept = []
    audit = []
    pixel_hashes = {}
    perceptual_hashes = []

    conflicts = 0

    print("\nValidating and checking images...")

    for record in tqdm(
        ordered_records,
        unit="image"
    ):

        path = ROOT / record["image_path"]

        item = {
            "image_path": record["image_path"],
            "label": record["label"],
            "source": record["source"],
            "split": record["split"],
            "width": "",
            "height": "",
            "format": "",
            "mode": "",
            "file_size": "",
            "status": "accepted",
            "reason": "",
            "matching_image": "",
            "hamming_distance": ""
        }

        try:

            actual_hash = calculate_file_hash(path)

            if actual_hash != record["sha256"]:

                raise ValueError(
                    "File hash differs from manifest"
                )

            metadata = inspect_image(
                path,
                config["minimum_dimension"]
            )

            for field in [
                "width",
                "height",
                "format",
                "mode",
                "file_size"
            ]:

                item[field] = metadata[field]

        except Exception as error:

            item["status"] = "rejected"
            item["reason"] = str(error)

            audit.append(item)

            continue

        pixel_hash = metadata["pixel_hash"]

        phash = metadata["perceptual_hash"]

        # Detect identical decoded images.

        if pixel_hash in pixel_hashes:

            previous = pixel_hashes[pixel_hash]

            item["status"] = "rejected"

            item["reason"] = "Exact pixel duplicate"

            item["matching_image"] = (
                previous["image_path"]
            )

            if previous["label"] != record["label"]:

                item["reason"] = (
                    "Exact pixel duplicate - label conflict"
                )

                conflicts += 1

        else:

            # Detect possible near-duplicates
            # across different dataset splits.

            for previous_hash, previous in (
                perceptual_hashes
            ):

                if previous["split"] == record["split"]:

                    continue

                distance = hamming_distance(
                    phash,
                    previous_hash
                )

                if distance <= config["phash_threshold"]:

                    item["status"] = "rejected"

                    item["reason"] = (
                        "Cross-split near-duplicate candidate"
                    )

                    item["matching_image"] = (
                        previous["image_path"]
                    )

                    item["hamming_distance"] = distance

                    break

        if item["status"] == "accepted":

            kept.append(record)

            pixel_hashes[pixel_hash] = record

            perceptual_hashes.append(
                (phash, record)
            )

        audit.append(item)

    # Restore the original manifest ordering.

    kept_paths = {
        record["image_path"]
        for record in kept
    }

    clean_records = [
        record
        for record in records
        if record["image_path"] in kept_paths
    ]

    rejected = [
        item for item in audit
        if item["status"] == "rejected"
    ]

    audit_fields = [
        "image_path",
        "label",
        "source",
        "split",
        "width",
        "height",
        "format",
        "mode",
        "file_size",
        "status",
        "reason",
        "matching_image",
        "hamming_distance"
    ]

    write_csv(
        ROOT / config["audit_file"],
        audit,
        audit_fields
    )

    output = ROOT / config["output_directory"]

    summary = {
        "input_images": len(records),
        "accepted_images": len(clean_records),
        "rejected_images": len(rejected),
        "label_conflicts": conflicts,
        "phash_threshold": config["phash_threshold"],
        "rejection_reasons": dict(
            Counter(
                item["reason"] for item in rejected
            )
        ),
        "image_formats": dict(
            Counter(
                item["format"]
                for item in audit
                if item["format"]
            )
        ),
        "splits": {}
    }

    for split_name in [
        "train",
        "validation",
        "test"
    ]:

        original = [
            record for record in records
            if record["split"] == split_name
        ]

        cleaned = [
            record for record in clean_records
            if record["split"] == split_name
        ]

        authentic = sum(
            record["label"] == "0"
            for record in cleaned
        )

        synthetic = sum(
            record["label"] == "1"
            for record in cleaned
        )

        summary["splits"][split_name] = {
            "before": len(original),
            "after": len(cleaned),
            "authentic": authentic,
            "synthetic": synthetic
        }

    summary_path = ROOT / config["summary_file"]

    summary_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    with open(
        summary_path,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            summary,
            file,
            indent=4
        )

    print("\nPREPROCESSING SUMMARY")
    print("-" * 60)

    print(f"Original images: {len(records)}")
    print(f"Accepted images: {len(clean_records)}")
    print(f"Rejected images: {len(rejected)}")
    print(f"Label conflicts: {conflicts}")

    for split_name, statistics in (
        summary["splits"].items()
    ):

        print(
            f"{split_name}: "
            f"{statistics['before']} -> "
            f"{statistics['after']}"
        )

    print("\nRejection reasons:")

    for reason, count in (
        summary["rejection_reasons"].items()
    ):

        print(f"{reason}: {count}")

    # Stop on conflicting duplicate labels.

    if conflicts:

        raise RuntimeError(
            "Label conflicts require manual review. "
            "Check preprocessing_audit.csv."
        )

    # Verify authentic-only training and validation.

    for split_name in ["train", "validation"]:

        statistics = summary["splits"][split_name]

        if (
            statistics["after"] == 0
            or statistics["synthetic"] != 0
        ):

            raise RuntimeError(
                f"Invalid {split_name} split"
            )

    if (
        summary["splits"]["test"]["authentic"] == 0
        or summary["splits"]["test"]["synthetic"] == 0
    ):

        raise RuntimeError(
            "Test split must contain both classes"
        )

    if len(clean_records) + len(rejected) != len(records):

        raise RuntimeError(
            "Image count mismatch"
        )

    # Save clean manifests without overwriting originals.

    write_csv(
        output / "clean_manifest.csv",
        clean_records,
        fields
    )

    for split_name in [
        "train",
        "validation",
        "test"
    ]:

        split_records = [
            record
            for record in clean_records
            if record["split"] == split_name
        ]

        write_csv(
            output / f"clean_{split_name}.csv",
            split_records,
            fields
        )

    print("=" * 60)
    print("IMAGE PREPROCESSING SUCCESSFUL")
    print("=" * 60)


if __name__ == "__main__":

    main()