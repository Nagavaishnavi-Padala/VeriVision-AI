# Module 19 - Optimized Feature Extraction

## Objective

Extract semantic and forensic features from the expanded
authentic-source dataset and investigate their sensitivity
to common image transformations.

## Dataset

- Total images: 14,430
- Training images: 12,400
- Validation images: 2,030
- Reused original image features: 4,000
- Newly extracted image features: 10,430

## Feature Extraction

The existing frozen DINOv2 semantic extractor and
handcrafted forensic extractor were retained.

| Feature Group | Dimensions |
|---|---:|
| Semantic | 384 |
| Forensic | 72 |
| Combined | 456 |

Feature extraction supports checkpoint-based recovery
and reuses compatible previously extracted features.

## Feature Stability Analysis

Transformation sensitivity was evaluated using 4,300
original authentic training images and 8,100 paired
augmented images.

Feature differences were normalized using the standard
deviation of original training features.

| Transformation | Semantic Drift | Forensic Drift |
|---|---:|---:|
| Brightness | 0.0235 | 0.0694 |
| Gaussian Blur | 0.1088 | 1.0381 |
| Gaussian Noise | 0.0426 | 0.2995 |
| JPEG Compression | 0.0814 | 0.4080 |
| Resizing | 0.0280 | 0.4252 |
| Social Media Simulation | 0.0900 | 0.4484 |

The reported values represent median standardized
feature drift.

## Key Findings

Semantic features demonstrated greater transformation
stability across all six tested augmentation conditions.

Forensic features showed particularly high sensitivity
to resizing, Gaussian blur and compression.

These observations motivate the investigation of
semantic-dominant and stability-aware feature fusion.

Feature stability does not independently establish
AI-generation detection accuracy.

## Data Integrity

- Authentic-source training and validation only.
- No test data used for feature stability analysis.
- No parent-level split leakage.
- All extracted feature values are finite.
- Original model artifacts remain unchanged.
- All 200 automated tests passed.

## Visualization

![Feature Stability Analysis](../results/figures/optimized_features/transformation_stability.png)

## Next Stage

Module 20 will investigate model retraining,
stability-aware feature weighting and threshold
calibration using authentic validation images.