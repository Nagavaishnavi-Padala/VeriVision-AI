import json
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from src.features.semantic_extractor import (
    SemanticFeatureExtractor
)


ROOT = Path(__file__).resolve().parents[1]

with open(
    ROOT / "configs/semantic.yaml",
    encoding="utf-8"
) as file:

    config = yaml.safe_load(file)["semantic"]


print("=" * 60)
print("VERIVISION AI - DINOV2 MODEL CHECK")
print("=" * 60)

extractor = SemanticFeatureExtractor(
    model_name=config["model_name"],
    device=config["device"],
    image_size=config["image_size"]
)

information = extractor.model_information()

print("\nMODEL INFORMATION")

print(json.dumps(information, indent=4))

manifest = pd.read_csv(
    ROOT / config["input_manifest"]
)

sample = manifest.iloc[0]

image_path = ROOT / sample["image_path"]

embedding = extractor.extract_single(
    image_path
)

print("\nSAMPLE FEATURE EXTRACTION")

print("Image:", image_path)

print("Embedding shape:", embedding.shape)

print("Data type:", embedding.dtype)

print("First 10 values:", embedding[:10])

print("Minimum:", float(embedding.min()))

print("Maximum:", float(embedding.max()))

print("Mean:", float(embedding.mean()))

assert embedding.shape == (
    config["embedding_dim"],
)

assert np.isfinite(embedding).all()

assert information["frozen"]

assert information["evaluation_mode"]

print("=" * 60)
print("DINOV2 MODEL CHECK SUCCESSFUL")
print("=" * 60)
