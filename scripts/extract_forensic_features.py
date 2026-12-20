import hashlib
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from tqdm import tqdm

from src.features.forensic_extractor import (
    ForensicFeatureExtractor,
    FEATURE_NAMES
)


ROOT = Path(__file__).resolve().parents[1]

CONFIG_PATH = ROOT / "configs/forensic.yaml"

with open(CONFIG_PATH, encoding="utf-8") as file:

    config = yaml.safe_load(file)["forensic"]


def file_hash(path):

    with open(path, "rb") as file:

        return hashlib.file_digest(
            file, "sha256"
        ).hexdigest()


def save_checkpoint(path, features, completed):

    temporary = path.with_suffix(".tmp")

    with open(temporary, "wb") as file:

        np.savez_compressed(
            file,
            features=features,
            completed=completed
        )

    temporary.replace(path)


def main():

    start_time = time.time()

    manifest_path = ROOT / config["input_manifest"]

    manifest = pd.read_csv(manifest_path)

    output = ROOT / config["output_directory"]

    output.mkdir(
        parents=True,
        exist_ok=True
    )

    total = len(manifest)

    dimension = config["feature_dim"]

    interval = config["checkpoint_interval"]

    extractor = ForensicFeatureExtractor(
        patch_size=config["patch_size"]
    )

    if extractor.feature_dim != dimension:

        raise RuntimeError(
            "Feature dimension mismatch"
        )

    checkpoint_path = output / "checkpoint.npz"

    metadata_path = output / "metadata.json"

    metadata = {
        "manifest_sha256": file_hash(
            manifest_path
        ),
        "config_sha256": file_hash(
            CONFIG_PATH
        ),
        "extractor_sha256": file_hash(
            ROOT / "src/features/forensic_extractor.py"
        ),
        "preprocessor_sha256": file_hash(
            ROOT / "src/preprocessing/image_processor.py"
        ),
        "patch_size": config["patch_size"],
        "total_images": total,
        "feature_dim": dimension,
        "feature_names": FEATURE_NAMES
    }

    features = np.zeros(
        (total, dimension),
        dtype=np.float32
    )

    completed = np.zeros(
        total,
        dtype=bool
    )

    if checkpoint_path.exists():

        with open(
            metadata_path,
            encoding="utf-8"
        ) as file:

            previous = json.load(file)

        if previous != metadata:

            raise RuntimeError(
                "Checkpoint configuration mismatch"
            )

        with np.load(
            checkpoint_path,
            allow_pickle=False
        ) as checkpoint:

            features = checkpoint["features"]

            completed = checkpoint["completed"]

        if (
            features.shape != (total, dimension)
            or features.dtype != np.float32
            or completed.shape != (total,)
            or completed.dtype != bool
        ):

            raise RuntimeError(
                "Invalid checkpoint data"
            )

        if not np.isfinite(
            features[completed]
        ).all():

            raise RuntimeError(
                "Invalid checkpoint features"
            )

        print(
            f"Resuming: {completed.sum()}/{total}"
        )

    else:

        with open(
            metadata_path,
            "w",
            encoding="utf-8"
        ) as file:

            json.dump(
                metadata,
                file,
                indent=4
            )

    print("=" * 60)
    print("VERIVISION AI - FORENSIC EXTRACTION")
    print("=" * 60)

    print("Total images:", total)
    print("Feature dimension:", dimension)
    print("Patch size:", config["patch_size"])
    print("Remaining images:", int((~completed).sum()))

    processed = 0

    with tqdm(
        total=total,
        initial=int(completed.sum()),
        unit="image"
    ) as progress:

        try:

            for index in np.flatnonzero(~completed):

                record = manifest.iloc[index]

                image_path = ROOT / record["image_path"]

                if file_hash(image_path) != record["sha256"]:

                    raise RuntimeError(
                        f"Image changed: {image_path}"
                    )

                features[index] = (
                    extractor.extract_single(image_path)
                )

                completed[index] = True

                processed += 1

                progress.update(1)

                if processed % interval == 0:

                    save_checkpoint(
                        checkpoint_path,
                        features,
                        completed
                    )

        finally:

            save_checkpoint(
                checkpoint_path,
                features,
                completed
            )

    if not completed.all():

        raise RuntimeError(
            "Feature extraction incomplete"
        )

    np.save(
        output / "forensic_features.npy",
        features
    )

    manifest.to_csv(
        output / "feature_manifest.csv",
        index=False
    )

    with open(
        output / "feature_names.json",
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            FEATURE_NAMES,
            file,
            indent=4
        )

    split_summary = {}

    for split in [
        "train",
        "validation",
        "test"
    ]:

        mask = (
            manifest["split"].to_numpy() == split
        )

        split_features = features[mask]

        np.save(
            output / f"{split}_features.npy",
            split_features
        )

        manifest.loc[mask].to_csv(
            output / f"{split}_manifest.csv",
            index=False
        )

        split_summary[split] = {
            "images": int(mask.sum()),
            "feature_shape": list(
                split_features.shape
            )
        }

    summary = {
        "total_images": total,
        "feature_dim": dimension,
        "feature_shape": list(features.shape),
        "dtype": str(features.dtype),
        "all_finite": bool(
            np.isfinite(features).all()
        ),
        "patch_size": config["patch_size"],
        "feature_groups": {
            "FFT": 16,
            "DCT": 16,
            "Noise": 12,
            "Compression": 8,
            "LBP": 20
        },
        "manifest_sha256": metadata[
            "manifest_sha256"
        ],
        "execution_time_seconds": round(
            time.time() - start_time,
            2
        ),
        "splits": split_summary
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

    print("\nFORENSIC EXTRACTION SUMMARY")
    print("-" * 60)

    print("Total images:", total)
    print("Feature shape:", features.shape)
    print("Data type:", features.dtype)
    print("All values finite:", summary["all_finite"])

    for split, info in split_summary.items():

        print(f"{split}: {info['feature_shape']}")

    print(
        "Execution time:",
        summary["execution_time_seconds"],
        "seconds"
    )

    print("Output directory:", output)

    print("=" * 60)
    print("FORENSIC FEATURE EXTRACTION SUCCESSFUL")
    print("=" * 60)


if __name__ == "__main__":

    main()