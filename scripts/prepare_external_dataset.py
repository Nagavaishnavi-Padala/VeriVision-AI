import hashlib
import io
import json
import random
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq
import yaml

from huggingface_hub import hf_hub_download
from PIL import Image
from tqdm import tqdm


ROOT = Path(__file__).resolve().parents[1]

CONFIG = yaml.safe_load(
    (ROOT / "configs/robustness.yaml").read_text(
        encoding="utf-8"
    )
)

GENERATORS = {
    0: "Real",
    1: "ADM",
    2: "BigGAN",
    3: "GLIDE",
    4: "Midjourney",
    6: "SD15",
    7: "VQDM",
    8: "Wukong",
}


def main():

    print("=" * 60)
    print("VERIVISION AI - EXTERNAL DATASET PREPARATION")
    print("=" * 60)

    cfg = CONFIG["external_dataset"]

    download_dir = ROOT / cfg["download_directory"]
    output_dir = ROOT / cfg["output_directory"]
    manifest_path = ROOT / cfg["manifest"]

    results_dir = ROOT / CONFIG["paths"]["results"]

    download_dir.mkdir(parents=True, exist_ok=True)
    output_dir.mkdir(parents=True, exist_ok=True)
    results_dir.mkdir(parents=True, exist_ok=True)

    existing = pd.read_csv(
        ROOT / CONFIG["paths"]["clean_manifest"]
    )

    existing_hashes = set(
        existing["sha256"].astype(str)
    )

    files = []

    print("\nDownloading validation shards...")

    for index in range(4):

        filename = (
            f"data/validation-{index:05d}"
            f"-of-00004.parquet"
        )

        path = hf_hub_download(
            repo_id=cfg["repo_id"],
            repo_type="dataset",
            revision=cfg["revision"],
            filename=filename,
            local_dir=str(download_dir),
        )

        files.append(Path(path))

    print("\n[PASS] Dataset shards downloaded")

    candidates = {
        key: [] for key in GENERATORS
    }

    for file_index, path in enumerate(files):

        parquet = pq.ParquetFile(path)

        offset = 0

        for batch in parquet.iter_batches(
            batch_size=256,
            columns=["label", "generator"]
        ):

            rows = batch.to_pylist()

            for index, row in enumerate(rows):

                label = int(row["label"])
                generator = int(row["generator"])

                if generator not in GENERATORS:
                    continue

                if label != int(generator != 0):
                    continue

                candidates[generator].append(
                    (file_index, offset + index)
                )

            offset += len(rows)

    rng = random.Random(CONFIG["random_seed"])

    selected = {}

    targets = {
        key: (
            cfg["authentic_samples"]
            if key == 0
            else cfg["samples_per_generator"]
        )
        for key in GENERATORS
    }

    for generator, positions in candidates.items():

        rng.shuffle(positions)

        target = targets[generator]

        if len(positions) < target:
            raise RuntimeError(
                f"Insufficient {GENERATORS[generator]} images"
            )

        # Select extra candidates to allow invalid or
        # duplicate images to be excluded.
        for rank, position in enumerate(
            positions[:target * 2]
        ):

            selected[position] = (
                generator,
                rank
            )

    accepted = {
        key: [] for key in GENERATORS
    }

    hashes = existing_hashes.copy()

    rejected = 0

    print("\nExtracting original stored image bytes...")

    for file_index, path in enumerate(files):

        parquet = pq.ParquetFile(path)
        offset = 0

        for batch in tqdm(
            parquet.iter_batches(
                batch_size=32,
                columns=["image", "label", "generator"]
            ),
            total=(parquet.metadata.num_rows + 31) // 32,
            desc=f"Shard {file_index + 1}"
        ):

            rows = batch.to_pylist()

            for index, row in enumerate(rows):

                position = (
                    file_index,
                    offset + index
                )

                if position not in selected:
                    continue

                generator, rank = selected[position]

                raw = row["image"]["bytes"]

                if not raw:
                    rejected += 1
                    continue

                digest = hashlib.sha256(raw).hexdigest()

                if digest in hashes:
                    rejected += 1
                    continue

                try:

                    with Image.open(io.BytesIO(raw)) as img:

                        width, height = img.size
                        image_format = img.format

                        if (
                            min(width, height) < 32
                            or width * height > 40_000_000
                            or len(raw) > 10 * 1024 * 1024
                            or image_format not in {
                                "JPEG", "PNG", "WEBP"
                            }
                            or getattr(img, "is_animated", False)
                        ):

                            rejected += 1
                            continue

                        img.verify()

                except Exception:

                    rejected += 1
                    continue

                extension = {
                    "JPEG": ".jpg",
                    "PNG": ".png",
                    "WEBP": ".webp",
                }[image_format]

                folder = output_dir / GENERATORS[generator]

                folder.mkdir(
                    parents=True,
                    exist_ok=True
                )

                destination = folder / (
                    digest + extension
                )

                destination.write_bytes(raw)

                hashes.add(digest)

                accepted[generator].append({
                    "rank": rank,
                    "image_path": destination.relative_to(
                        ROOT
                    ).as_posix(),
                    "label": int(generator != 0),
                    "source": "Tiny-GenImage",
                    "generator": GENERATORS[generator],
                    "sha256": digest,
                    "split": "external_test",
                    "format": image_format,
                    "width": width,
                    "height": height,
                    "shard": path.name,
                    "row_index": offset + index,
                })

            offset += len(rows)

    records = []

    for generator, images in accepted.items():

        images.sort(
            key=lambda row: row["rank"]
        )

        target = targets[generator]

        if len(images) < target:

            raise RuntimeError(
                f"Insufficient valid images for "
                f"{GENERATORS[generator]}: "
                f"{len(images)}/{target}"
            )

        for row in images[:target]:

            row.pop("rank")
            records.append(row)

        # Remove candidates not selected for the benchmark.
        for row in images[target:]:

            (ROOT / row["image_path"]).unlink(
                missing_ok=True
            )

    manifest = pd.DataFrame(records)

    manifest.to_csv(
        manifest_path,
        index=False
    )

    manifest.to_csv(
        results_dir / "external_manifest.csv",
        index=False
    )

    summary = {
        "dataset": cfg["repo_id"],
        "revision": cfg["revision"],
        "source_split": cfg["split"],
        "total_images": len(manifest),
        "authentic_images": int(
            (manifest["label"] == 0).sum()
        ),
        "synthetic_images": int(
            (manifest["label"] == 1).sum()
        ),
        "rejected_candidates": rejected,
        "generator_distribution": {
            str(key): int(value)
            for key, value in manifest[
                "generator"
            ].value_counts().items()
        },
        "exact_duplicate_check": True,
        "used_for_training": False,
        "used_for_calibration": False,
    }

    (results_dir / "external_dataset_summary.json").write_text(
        json.dumps(summary, indent=4),
        encoding="utf-8"
    )

    print("\nEXTERNAL DATASET SUMMARY")
    print(json.dumps(summary, indent=4))

    print("=" * 60)
    print("EXTERNAL DATASET PREPARATION SUCCESSFUL")
    print("=" * 60)


if __name__ == "__main__":
    main()