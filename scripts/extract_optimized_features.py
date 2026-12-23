import json
import hashlib
import time
from pathlib import Path

import numpy as np
import pandas as pd
from tqdm import tqdm

from src.models.image_predictor import ImagePredictor

from scripts.extend_authentic_dataset import (
    file_hash,
    model_snapshot
)


ROOT = Path(__file__).resolve().parents[1]

CACHE = ROOT / "features_cache/optimization_v2"

METRICS = ROOT / "results/metrics/optimized_features"

MANIFEST = (
    ROOT /
    "data/optimization/splits/expanded_v2_manifest.csv"
)

EXCLUSIONS = (
    ROOT /
    "data/optimization/splits/excluded_openimages.txt"
)

CHECKPOINT = CACHE / "checkpoint.npz"

SEMANTIC_DIM = 384
FORENSIC_DIM = 72

SAVE_INTERVAL = 256


def prepare_manifest():

    df = pd.read_csv(MANIFEST)

    if set(df["label"]) != {0}:

        raise RuntimeError(
            "Dataset must contain authentic-source images only"
        )

    if set(df["split"]) != {"train", "validation"}:

        raise RuntimeError("Unexpected dataset split")

    if not df["sha256"].is_unique:

        raise RuntimeError("Duplicate image hashes")

    if EXCLUSIONS.exists():

        excluded_ids = {

            line.strip().lower()

            for line in EXCLUSIONS.read_text(
                encoding="utf-8"
            ).splitlines()

            if line.strip()
            and not line.startswith("#")
        }

        originals = df[
            (df["source"] == "Open Images")
            & (df["augmentation"] == "original")
        ].copy()

        originals["image_id"] = originals[
            "image_path"
        ].map(
            lambda path: Path(path).stem.lower()
        )

        unknown = excluded_ids - set(
            originals["image_id"]
        )

        if unknown:

            raise RuntimeError(
                f"Unknown excluded IDs: {unknown}"
            )

        excluded_parents = originals.loc[
            originals["image_id"].isin(excluded_ids),
            "parent_id"
        ]

        df = df[
            ~df["parent_id"].isin(excluded_parents)
        ]

    df = df.reset_index(drop=True)

    if df.groupby(
        "parent_id"
    )["split"].nunique().max() != 1:

        raise RuntimeError("Parent split leakage")

    return df


def load_existing_features():

    lookup = {}

    checksums = {}

    for split in ["train", "validation"]:

        semantic_dir = (
            ROOT / "features_cache/semantic"
        )

        forensic_dir = (
            ROOT / "features_cache/forensic"
        )

        sm = pd.read_csv(
            semantic_dir / f"{split}_manifest.csv"
        )

        fm = pd.read_csv(
            forensic_dir / f"{split}_manifest.csv"
        )

        columns = [
            "image_path", "sha256", "label", "split"
        ]

        if not sm[columns].equals(fm[columns]):

            raise RuntimeError(
                "Existing feature manifests are misaligned"
            )

        if set(sm["label"]) != {0}:

            raise RuntimeError(
                "Non-authentic cached training features"
            )

        if set(sm["split"]) != {split}:

            raise RuntimeError("Invalid cached split")

        semantic_path = (
            semantic_dir / f"{split}_features.npy"
        )

        forensic_path = (
            forensic_dir / f"{split}_features.npy"
        )

        semantic = np.load(
            semantic_path,
            mmap_mode="r"
        )

        forensic = np.load(
            forensic_path,
            mmap_mode="r"
        )

        if semantic.shape != (
            len(sm), SEMANTIC_DIM
        ):

            raise RuntimeError("Semantic shape mismatch")

        if forensic.shape != (
            len(sm), FORENSIC_DIM
        ):

            raise RuntimeError("Forensic shape mismatch")

        if (
            not np.isfinite(semantic).all()
            or not np.isfinite(forensic).all()
        ):

            raise RuntimeError(
                "Invalid existing feature values"
            )

        for index, row in enumerate(
            sm.itertuples(index=False)
        ):

            key = (row.sha256, split)

            lookup[key] = (
                semantic[index].copy(),
                forensic[index].copy()
            )

        for path in [
            semantic_path,
            forensic_path,
            semantic_dir / f"{split}_manifest.csv",
            forensic_dir / f"{split}_manifest.csv"
        ]:

            checksums[
                path.relative_to(ROOT).as_posix()
            ] = file_hash(path)

    return lookup, checksums


def save_checkpoint(
    semantic,
    forensic,
    completed,
    identity
):

    temporary = CACHE / "checkpoint.tmp.npz"

    np.savez_compressed(
        temporary,
        semantic=semantic,
        forensic=forensic,
        completed=completed,
        identity=identity
    )

    temporary.replace(CHECKPOINT)


def main():

    start = time.perf_counter()

    CACHE.mkdir(parents=True, exist_ok=True)

    METRICS.mkdir(parents=True, exist_ok=True)

    print("=" * 65)
    print("VERIVISION AI - OPTIMIZED FEATURE EXTRACTION")
    print("=" * 65)

    manifest = prepare_manifest()

    old_models = model_snapshot()

    existing, source_checksums = (
        load_existing_features()
    )

    manifest_hash = hashlib.sha256(
        manifest.to_csv(
            index=False
        ).encode("utf-8")
    ).hexdigest()

    metadata = {
        "version": 1,
        "manifest_sha256": manifest_hash,
        "semantic_dim": SEMANTIC_DIM,
        "forensic_dim": FORENSIC_DIM,
        "source_checksums": source_checksums,
        "model_checksums": old_models
    }

    for name in [
        "src/features/semantic_extractor.py",
        "src/features/forensic_extractor.py",
        "src/preprocessing/image_processor.py",
        "configs/semantic.yaml",
        "configs/forensic.yaml",
        "configs/prediction.yaml",
        "features_cache/semantic/metadata.json",
        "features_cache/forensic/metadata.json"
    ]:

        metadata[name] = file_hash(ROOT / name)

    identity = json.dumps(
        metadata,
        sort_keys=True
    )

    count = len(manifest)

    semantic = np.zeros(
        (count, SEMANTIC_DIM),
        dtype=np.float32
    )

    forensic = np.zeros(
        (count, FORENSIC_DIM),
        dtype=np.float32
    )

    completed = np.zeros(
        count,
        dtype=bool
    )

    if CHECKPOINT.exists():

        with np.load(CHECKPOINT) as saved:

            if saved["identity"].item() != identity:

                raise RuntimeError(
                    "Checkpoint is incompatible "
                    "with the current dataset"
                )

            semantic = saved["semantic"]
            forensic = saved["forensic"]
            completed = saved["completed"]

        if (
            semantic.shape != (count, SEMANTIC_DIM)
            or forensic.shape != (count, FORENSIC_DIM)
            or completed.shape != (count,)
            or completed.dtype != bool
        ):

            raise RuntimeError(
                "Invalid checkpoint dimensions"
            )

        if (
            not np.isfinite(semantic[completed]).all()
            or not np.isfinite(forensic[completed]).all()
        ):

            raise RuntimeError("Invalid checkpoint values")

    reusable = sum(

        (row.sha256, row.split) in existing

        for row in manifest.itertuples(index=False)
    )

    print("Total images:", count)
    print("Reusable original features:", reusable)
    print("New feature extraction required:", count - reusable)
    print("Checkpoint completed:", int(completed.sum()))

    # Load the original compatible feature extractors.

    predictor = ImagePredictor()

    print("Device:", predictor.semantic_extractor.device)

    processed = 0

    try:

        for index, row in enumerate(
            tqdm(
                manifest.itertuples(index=False),
                total=count,
                desc="Processing images"
            )
        ):

            path = ROOT / row.image_path

            if file_hash(path) != row.sha256:

                raise RuntimeError(
                    f"Image changed: {path}"
                )

            if completed[index]:
                continue

            key = (row.sha256, row.split)

            if key in existing:

                semantic_vector, forensic_vector = (
                    existing[key]
                )

            else:

                semantic_vector = (
                    predictor.semantic_extractor
                    .extract_single(path)
                )

                forensic_vector = (
                    predictor.forensic_extractor
                    .extract_single(path)
                )

            semantic_vector = np.asarray(
                semantic_vector,
                dtype=np.float32
            ).reshape(-1)

            forensic_vector = np.asarray(
                forensic_vector,
                dtype=np.float32
            ).reshape(-1)

            if semantic_vector.size != SEMANTIC_DIM:

                raise RuntimeError(
                    "Incorrect semantic dimension"
                )

            if forensic_vector.size != FORENSIC_DIM:

                raise RuntimeError(
                    "Incorrect forensic dimension"
                )

            if (
                not np.isfinite(semantic_vector).all()
                or not np.isfinite(forensic_vector).all()
            ):

                raise RuntimeError(
                    f"Invalid features: {path}"
                )

            semantic[index] = semantic_vector
            forensic[index] = forensic_vector

            completed[index] = True

            processed += 1

            if processed % SAVE_INTERVAL == 0:

                save_checkpoint(
                    semantic,
                    forensic,
                    completed,
                    identity
                )

    finally:

        save_checkpoint(
            semantic,
            forensic,
            completed,
            identity
        )

    if not completed.all():

        raise RuntimeError(
            "Feature extraction is incomplete"
        )

    if old_models != model_snapshot():

        raise RuntimeError(
            "Original model artifacts changed"
        )

    np.save(
        CACHE / "semantic_features.npy",
        semantic
    )

    np.save(
        CACHE / "forensic_features.npy",
        forensic
    )

    manifest.to_csv(
        CACHE / "feature_manifest.csv",
        index=False
    )

    split_summary = {}

    for split in ["train", "validation"]:

        mask = manifest["split"].eq(split).to_numpy()

        np.save(
            CACHE / f"semantic_{split}.npy",
            semantic[mask]
        )

        np.save(
            CACHE / f"forensic_{split}.npy",
            forensic[mask]
        )

        manifest.loc[mask].to_csv(
            CACHE / f"{split}_manifest.csv",
            index=False
        )

        split_summary[split] = {

            "images": int(mask.sum()),

            "semantic_shape": list(
                semantic[mask].shape
            ),

            "forensic_shape": list(
                forensic[mask].shape
            )
        }

    summary = {

        "total_images": count,

        "reused_features": reusable,

        "new_features": count - reusable,

        "semantic_shape": list(semantic.shape),

        "forensic_shape": list(forensic.shape),

        "dtype": "float32",

        "all_finite": True,

        "authentic_only": True,

        "test_data_used": False,

        "model_artifacts_unchanged": True,

        "model_checksums": old_models,

        "manifest_sha256": manifest_hash,

        "splits": split_summary,

        "current_run_seconds": round(
            time.perf_counter() - start,
            2
        )
    }

    with open(
        CACHE / "metadata.json",
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(metadata, file, indent=4)

    with open(
        METRICS / "optimized_features_summary.json",
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(summary, file, indent=4)

    print("\nFEATURE EXTRACTION SUMMARY")

    print(json.dumps(summary, indent=4))

    print("OPTIMIZED FEATURE EXTRACTION SUCCESSFUL")


if __name__ == "__main__":
    main()