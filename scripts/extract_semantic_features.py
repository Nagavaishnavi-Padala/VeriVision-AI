import hashlib
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from tqdm import tqdm

from src.features.semantic_extractor import (
    SemanticFeatureExtractor
)


ROOT = Path(__file__).resolve().parents[1]

with open(
    ROOT / "configs/semantic.yaml",
    encoding="utf-8"
) as file:

    config = yaml.safe_load(file)["semantic"]


def file_hash(path):

    with open(path, "rb") as file:

        return hashlib.file_digest(
            file,
            "sha256"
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

    manifest_path = (
        ROOT / config["input_manifest"]
    )

    manifest = pd.read_csv(manifest_path)

    output = ROOT / config["output_directory"]

    output.mkdir(
        parents=True,
        exist_ok=True
    )

    checkpoint_path = output / "checkpoint.npz"

    metadata_path = output / "metadata.json"

    total = len(manifest)

    dimension = config["embedding_dim"]

    batch_size = config["batch_size"]

    extractor = SemanticFeatureExtractor(
        model_name=config["model_name"],
        device=config["device"],
        image_size=config["image_size"]
    )

    assert extractor.embedding_dim == dimension

    metadata = {
        "model_name": config["model_name"],
        "image_size": config["image_size"],
        "embedding_dim": dimension,
        "total_images": total,
        "manifest_sha256": file_hash(manifest_path),
        "extractor_sha256": file_hash(
            ROOT / "src/features/semantic_extractor.py"
        ),
        "preprocessor_sha256": file_hash(
            ROOT / "src/preprocessing/image_processor.py"
        ),
        "model_revision": getattr(
            extractor.model.config,
            "_commit_hash",
            None
        ),
        "device": str(extractor.device)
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

        if not metadata_path.exists():

            raise RuntimeError(
                "Checkpoint metadata is missing."
            )

        with open(
            metadata_path,
            encoding="utf-8"
        ) as file:

            previous_metadata = json.load(file)

        if previous_metadata != metadata:

            raise RuntimeError(
                "Checkpoint configuration mismatch. "
                "Review existing cache before restarting."
            )

        with np.load(
            checkpoint_path,
            allow_pickle=False
        ) as checkpoint:

            features = checkpoint["features"]

            completed = checkpoint["completed"]

        if features.shape != (total, dimension):

            raise RuntimeError(
                "Invalid checkpoint feature shape"
            )

        if completed.shape != (total,):

            raise RuntimeError(
                "Invalid checkpoint completion shape"
            )

        if not np.isfinite(
            features[completed]
        ).all():

            raise RuntimeError(
                "Checkpoint contains invalid features"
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

    remaining = np.flatnonzero(
        ~completed
    )

    print("=" * 60)
    print("VERIVISION AI - SEMANTIC EXTRACTION")
    print("=" * 60)

    print("Total images:", total)

    print("Remaining images:", len(remaining))

    print("Embedding dimension:", dimension)

    print("Batch size:", batch_size)

    batches_processed = 0

    with tqdm(
        total=total,
        initial=int(completed.sum()),
        unit="image"
    ) as progress:

        try:

            for start in range(
                0,
                len(remaining),
                batch_size
            ):

                indices = remaining[
                    start:start + batch_size
                ]

                paths = [
                    ROOT / manifest.iloc[index]["image_path"]
                    for index in indices
                ]

                embeddings = extractor.extract_batch(
                    paths
                )

                expected_shape = (
                    len(indices),
                    dimension
                )

                if embeddings.shape != expected_shape:

                    raise RuntimeError(
                        "Unexpected embedding shape"
                    )

                if not np.isfinite(embeddings).all():

                    raise RuntimeError(
                        "Invalid embedding values"
                    )

                features[indices] = embeddings

                completed[indices] = True

                progress.update(len(indices))

                batches_processed += 1

                # Save every 25 batches.

                if batches_processed % 25 == 0:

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
            "Feature extraction is incomplete"
        )

    np.save(
        output / "semantic_features.npy",
        features
    )

    manifest.to_csv(
        output / "feature_manifest.csv",
        index=False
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
        **metadata,
        **extractor.model_information(),
        "feature_shape": list(features.shape),
        "dtype": str(features.dtype),
        "all_finite": bool(
            np.isfinite(features).all()
        ),
        "feature_min": float(features.min()),
        "feature_max": float(features.max()),
        "feature_mean": float(features.mean()),
        "feature_std": float(features.std()),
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

    print("\nFEATURE EXTRACTION SUMMARY")
    print("-" * 60)

    print("Total images:", total)

    print("Feature shape:", features.shape)

    print("Data type:", features.dtype)

    print(
        "All values finite:",
        np.isfinite(features).all()
    )

    for split, information in split_summary.items():

        print(
            f"{split}: "
            f"{information['feature_shape']}"
        )

    print(
        "Execution time:",
        summary["execution_time_seconds"],
        "seconds"
    )

    print("Output directory:", output)

    print("=" * 60)
    print("SEMANTIC FEATURE EXTRACTION SUCCESSFUL")
    print("=" * 60)


if __name__ == "__main__":

    main()
