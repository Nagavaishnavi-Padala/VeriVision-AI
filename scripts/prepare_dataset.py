import csv
import json
import random
import hashlib
from pathlib import Path
from collections import defaultdict, Counter

import yaml
from tqdm import tqdm


ROOT = Path(__file__).resolve().parents[1]

with open(ROOT / "configs/dataset.yaml", encoding="utf-8") as file:
    config = yaml.safe_load(file)["dataset"]

rng = random.Random(config["random_seed"])
formats = set(config["supported_formats"])
seen_hashes = set()


def calculate_hash(path):
    sha256 = hashlib.sha256()

    with open(path, "rb") as file:
        for chunk in iter(lambda: file.read(65536), b""):
            sha256.update(chunk)

    return sha256.hexdigest()


def collect_images(settings):

    directory = ROOT / settings["directory"]
    label = settings["label"]

    paths = sorted(
        path for path in directory.rglob("*")
        if path.is_file()
        and path.suffix.lower() in formats
    )

    records = []

    for path in tqdm(paths, desc=settings["name"]):

        image_hash = calculate_hash(path)

        if image_hash in seen_hashes:
            continue

        seen_hashes.add(image_hash)

        records.append({
            "image_path": path.relative_to(ROOT).as_posix(),
            "label": label,
            "source": settings["name"],
            "generator": (
                path.parent.name
                if label == 1
                else "camera_or_real_source"
            ),
            "sha256": image_hash
        })

    return records


def write_csv(path, records):

    fields = [
        "image_path",
        "label",
        "source",
        "generator",
        "sha256",
        "split"
    ]

    with open(path, "w", newline="", encoding="utf-8") as file:

        writer = csv.DictWriter(
            file,
            fieldnames=fields
        )

        writer.writeheader()
        writer.writerows(records)


def main():

    print("=" * 60)
    print("VERIVISION AI - DATASET PREPARATION")
    print("=" * 60)

    authentic = collect_images(config["authentic"])
    synthetic = collect_images(config["synthetic"])

    print(f"\nUnique authentic images: {len(authentic)}")
    print(f"Unique synthetic images: {len(synthetic)}")

    split = config["split"]

    n_train = split["train_authentic"]
    n_val = split["validation_authentic"]
    n_test_real = split["test_authentic"]
    n_test_fake = split["test_synthetic"]

    required_real = n_train + n_val + n_test_real

    if len(authentic) < required_real:
        raise ValueError(
            f"Need {required_real} unique authentic images, "
            f"but found {len(authentic)}."
        )

    if len(synthetic) < n_test_fake:
        raise ValueError(
            f"Need {n_test_fake} unique synthetic images, "
            f"but found {len(synthetic)}."
        )

    rng.shuffle(authentic)

    train = authentic[:n_train]

    validation = authentic[
        n_train:n_train + n_val
    ]

    test_real = authentic[
        n_train + n_val:required_real
    ]

    groups = defaultdict(list)

    for record in synthetic:
        groups[record["generator"]].append(record)

    for records in groups.values():
        rng.shuffle(records)

    test_fake = []

    while len(test_fake) < n_test_fake:

        for generator in sorted(groups):

            if groups[generator]:
                test_fake.append(groups[generator].pop())

            if len(test_fake) == n_test_fake:
                break

    test = test_real + test_fake
    rng.shuffle(test)

    for record in train:
        record["split"] = "train"

    for record in validation:
        record["split"] = "validation"

    for record in test:
        record["split"] = "test"

    manifest = train + validation + test

    output = ROOT / config["output"]["directory"]
    output.mkdir(parents=True, exist_ok=True)

    write_csv(output / config["output"]["train"], train)

    write_csv(
        output / config["output"]["validation"],
        validation
    )

    write_csv(output / config["output"]["test"], test)

    write_csv(
        output / config["output"]["manifest"],
        manifest
    )

    summary = {
        "random_seed": config["random_seed"],
        "total_images": len(manifest),
        "authentic_images": required_real,
        "synthetic_images": len(test_fake),
        "splits": {
            "train": {
                "authentic": len(train),
                "synthetic": 0,
                "total": len(train)
            },
            "validation": {
                "authentic": len(validation),
                "synthetic": 0,
                "total": len(validation)
            },
            "test": {
                "authentic": len(test_real),
                "synthetic": len(test_fake),
                "total": len(test)
            }
        },
        "generator_distribution": dict(
            Counter(
                record["generator"]
                for record in test_fake
            )
        )
    }

    with open(
        output / config["output"]["summary"],
        "w",
        encoding="utf-8"
    ) as file:
        json.dump(summary, file, indent=4)

    print("\nDATASET SPLIT SUMMARY")
    print("-" * 60)
    print(f"Training images:   {len(train)}")
    print(f"Validation images: {len(validation)}")
    print(f"Testing images:    {len(test)}")
    print(f"Total images:      {len(manifest)}")

    print("\nGenerator distribution:")

    for generator, count in sorted(
        summary["generator_distribution"].items()
    ):
        print(f"{generator}: {count}")

    print(f"\nOutput directory: {output}")
    print("=" * 60)
    print("DATASET PREPARATION SUCCESSFUL")
    print("=" * 60)


if __name__ == "__main__":
    main()
