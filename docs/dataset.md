# VeriVision AI - Dataset Documentation

## 1. Dataset Overview

The project uses authentic and AI-generated images
to evaluate zero-shot image detection.

| Dataset | Category | Images |
|---|---|---:|
| MS COCO 2017 | Authentic | 5000 |
| Synthbuster | AI-generated | 1000 |
| Total | Combined | 6000 |

## 2. Authentic Dataset

- Dataset: MS COCO 2017 Validation Images
- Number of images: 5000
- Label: 0
- Official source: https://cocodataset.org/#download
- Download mirror:
  https://huggingface.co/datasets/pcuenq/coco-2017-mirror

## 3. Synthetic Dataset

- Dataset: Synthbuster
- Number of selected images: 1000
- Label: 1
- Source: https://zenodo.org/records/10066460
- Download method: Selective HTTP range extraction
- Sampling: Balanced random sampling across generators
- Random seed: 42
- Original image bytes preserved

### Generator Distribution

| Generator | Images |
|---|---:|
| DALL-E 2 | 112 |
| DALL-E 3 | 111 |
| Adobe Firefly | 111 |
| Glide | 111 |
| Midjourney v5 | 111 |
| Stable Diffusion 1.3 | 111 |
| Stable Diffusion 1.4 | 111 |
| Stable Diffusion 2 | 111 |
| Stable Diffusion XL | 111 |
| Total | 1000 |

## 4. Dataset Splitting

| Split | Authentic | Synthetic | Total |
|---|---:|---:|---:|
| Training | 3500 | 0 | 3500 |
| Validation | 500 | 0 | 500 |
| Testing | 1000 | 1000 | 2000 |
| Total | 5000 | 1000 | 6000 |

## 5. Zero-Shot Learning Protocol

The anomaly detector is trained exclusively using
authentic images.

Validation uses authentic images for threshold
calibration.

AI-generated images are reserved for final testing.

Synthetic images must not be used for model fitting,
feature selection or threshold optimization.

## 6. Dataset Validation

- Exact duplicate detection using SHA-256.
- Verification of image paths.
- Verification of dataset split counts.
- Authentic-only training and validation.
- Verification of generator diversity.
- Reproducible sampling using random seed 42.

Image decoding and near-duplicate checks are
performed during the preprocessing module.

## 7. Limitations

This dataset represents the initial experimental
benchmark rather than a comprehensive evaluation.

Differences in image format, resolution, content
and compression between datasets may introduce
dataset-specific biases.

Further evaluation using additional datasets
and controlled post-processing is required.

## 8. Storage

Raw datasets are stored locally and excluded
from Git version control.

Dataset manifests, statistics, configuration files
and visualization graphs are tracked for
reproducibility.
