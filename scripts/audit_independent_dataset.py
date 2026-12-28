
import json
from pathlib import Path

import pandas as pd

from tqdm import tqdm

from scripts.extend_authentic_dataset import (
    fingerprints,
    file_hash
)


ROOT = Path(__file__).resolve().parents[1]

DATA = ROOT / "data/evaluation_v2"

OUTPUT = ROOT / "artifacts/independent_validation_v2"

EXTENSIONS = {
    ".jpg", ".jpeg", ".png", ".webp"
}

MINIMUM_PER_CLASS = 4

PHASH_THRESHOLD = 4


def list_images(directory):

    if not directory.exists():

        raise FileNotFoundError(directory)

    result = {}

    for path in sorted(directory.iterdir()):

        if (
            not path.is_file()
            or path.suffix.lower() not in EXTENSIONS
        ):

            continue

        key = path.stem.casefold()

        if key in result:

            raise RuntimeError(
                f"Duplicate filename stem: {path}"
            )

        result[key] = path

    return result


def collect_pairs():

    groups = [
        ("authentic", "", 0),
        ("synthetic", "chatgpt", 1),
        ("synthetic", "gemini", 1),
        ("synthetic", "other", 1)
    ]

    pairs = []

    for category, generator, label in groups:

        original_dir = DATA / category / "original"

        whatsapp_dir = DATA / category / "whatsapp"

        if generator:

            original_dir /= generator

            whatsapp_dir /= generator

        original = list_images(original_dir)

        whatsapp = list_images(whatsapp_dir)

        if set(original) != set(whatsapp):

            raise RuntimeError(
                f"Pair mismatch in {category}/{generator}\n"
                f"Missing WhatsApp copies: "
                f"{sorted(set(original) - set(whatsapp))}\n"
                f"Missing originals: "
                f"{sorted(set(whatsapp) - set(original))}"
            )

        for key in original:

            pairs.append({
                "parent_id": f"{category}/{generator}/{key}",
                "category": category,
                "generator": generator or "camera",
                "label": label,
                "original": original[key],
                "whatsapp": whatsapp[key]
            })

    for label in [0, 1]:

        count = sum(
            item["label"] == label
            for item in pairs
        )

        print(
            f"Label {label}: {count} complete pairs"
        )

        if count < MINIMUM_PER_CLASS:

            raise RuntimeError(
                f"At least {MINIMUM_PER_CLASS} "
                f"complete pairs required for label {label}"
            )

    return pairs


def distance(first, second):

    return (
        int(first) ^ int(second)
    ).bit_count()


def historical_fingerprints():

    cache = (
        ROOT
        / "features_cache/optimization_v2"
        / "feature_manifest.csv"
    )

    with open(
        ROOT
        / "results/metrics/optimized_models"
        / "training_summary.json",
        encoding="utf-8"
    ) as file:

        training = json.load(file)

    if file_hash(cache) != training[
        "feature_input_checksums"
    ]["feature_manifest.csv"]:

        raise RuntimeError(
            "Training manifest checksum mismatch"
        )

    expanded = pd.read_csv(cache)

    known_bytes = set(
        expanded["sha256"].astype(str)
    )

    known_pixels = set(
        expanded["pixel_sha256"].astype(str)
    )

    historical = []

    originals = expanded.loc[
        expanded["augmentation"].eq("original")
    ]

    paths = [
        ROOT / path
        for path in originals["image_path"]
    ]

    for filename in [
        "clean_test.csv",
        "external_test.csv"
    ]:

        manifest = pd.read_csv(
            ROOT / "data/splits" / filename
        )

        paths.extend(
            ROOT / path
            for path in manifest["image_path"]
        )

    paths.extend(
        path
        for path in (
            ROOT / "data/diagnostic"
        ).rglob("*")
        if path.is_file()
        and path.suffix.lower() in EXTENSIONS
    )

    paths = list(dict.fromkeys(paths))

    for path in tqdm(
        paths,
        desc="Checking historical images"
    ):

        digest, pixels, phash = fingerprints(path)

        known_bytes.add(digest)

        known_pixels.add(pixels)

        historical.append(
            (int(phash), str(path))
        )

    return known_bytes, known_pixels, historical


def main():

    print("=" * 65)

    print("VERIVISION AI - INDEPENDENT DATASET AUDIT")

    print("=" * 65)

    OUTPUT.mkdir(
        parents=True,
        exist_ok=True
    )

    pairs = collect_pairs()

    known_bytes, known_pixels, historical = (
        historical_fingerprints()
    )

    records = []

    issues = []

    warnings = []

    seen = []

    for pair in tqdm(
        pairs,
        desc="Auditing independent pairs"
    ):

        pair_fingerprints = {}

        for condition in [
            "original",
            "whatsapp"
        ]:

            path = pair[condition]

            digest, pixels, phash = fingerprints(path)

            pair_fingerprints[condition] = (
                digest,
                pixels,
                int(phash)
            )

            if (
                digest in known_bytes
                or pixels in known_pixels
            ):

                issues.append({
                    "image": str(path),
                    "reason": "Historical exact duplicate"
                })

            for old_hash, old_path in historical:

                if distance(
                    phash,
                    old_hash
                ) <= PHASH_THRESHOLD:

                    issues.append({
                        "image": str(path),
                        "reason": "Historical near duplicate",
                        "match": old_path
                    })

                    break

            for previous in seen:

                if previous["parent_id"] == pair["parent_id"]:

                    continue

                if (
                    digest == previous["sha256"]
                    or pixels == previous["pixel_sha256"]
                    or distance(
                        phash,
                        previous["phash"]
                    ) <= PHASH_THRESHOLD
                ):

                    issues.append({
                        "image": str(path),
                        "reason": "Duplicate across independent parents",
                        "match": previous["image_path"]
                    })

                    break

            record = {
                "image_path": path.relative_to(ROOT).as_posix(),
                "parent_id": pair["parent_id"],
                "category": pair["category"],
                "generator": pair["generator"],
                "label": pair["label"],
                "condition": condition,
                "sha256": digest,
                "pixel_sha256": pixels,
                "phash": int(phash)
            }

            records.append(record)

            seen.append(record)

        original = pair_fingerprints["original"]

        whatsapp = pair_fingerprints["whatsapp"]

        if original[0] == whatsapp[0]:

            warnings.append({
                "parent_id": pair["parent_id"],
                "reason": "Original and WhatsApp file bytes identical"
            })

        if distance(
            original[2],
            whatsapp[2]
        ) > 12:

            warnings.append({
                "parent_id": pair["parent_id"],
                "reason": "Possible mismatched image pair"
            })

    manifest = pd.DataFrame(records)

    summary = {
        "module": "21 Part 3",
        "total_pairs": len(pairs),
        "total_images": len(manifest),
        "authentic_images": int(
            manifest["label"].eq(0).sum()
        ),
        "synthetic_images": int(
            manifest["label"].eq(1).sum()
        ),
        "original_images": int(
            manifest["condition"].eq("original").sum()
        ),
        "whatsapp_images": int(
            manifest["condition"].eq("whatsapp").sum()
        ),
        "historical_images_fingerprinted": len(historical),
        "duplicate_issues": len(issues),
        "pair_warnings": len(warnings),
        "phash_threshold": PHASH_THRESHOLD,
        "audit_passed": len(issues) == 0,
        "predictions_performed": False
    }

    for filename, content in [
        ("audit_summary.json", summary),
        ("audit_issues.json", issues),
        ("pair_warnings.json", warnings)
    ]:

        with open(
            OUTPUT / filename,
            "w",
            encoding="utf-8"
        ) as file:

            json.dump(
                content,
                file,
                indent=4
            )

    print("\nDATASET AUDIT SUMMARY")

    print(json.dumps(summary, indent=4))

    if issues:

        raise RuntimeError(
            "Duplicate candidates detected. "
            "Review audit_issues.json before evaluation."
        )

    manifest.to_csv(
        OUTPUT / "independent_manifest.csv",
        index=False
    )

    if warnings:

        print(
            "\n[WARNING] Review pair_warnings.json "
            "before proceeding."
        )

    print("\n[PASS] Dataset duplicate screening completed")

    print("INDEPENDENT DATASET AUDIT COMPLETED")


if __name__ == "__main__":
    main()
