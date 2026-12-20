# Module 06 - Feature Fusion and Dimensionality Reduction

## Objective

Combine semantic and forensic representations
into a unified feature space for anomaly detection.

## Input Features

| Feature Type | Dimensions |
|---|---:|
| Semantic (DINOv2) | 384 |
| Forensic | 72 |
| Combined | 456 |

## Feature Normalization

Independent StandardScaler transformations are
applied to the semantic and forensic representations.

Both scalers are fitted exclusively using authentic
training images.

## Feature Group Balancing

Semantic and forensic feature groups are weighted
by the inverse square root of their dimensionality.

This balances the aggregate contribution of the
two representations before concatenation.

## Feature Fusion

The normalized and weighted semantic and forensic
features are concatenated to produce a fixed
456-dimensional representation.

## Dimensionality Reduction

Principal Component Analysis (PCA) is used to retain
at least 95 percent of the training variance.

The resulting number of components is determined
automatically from the authentic training dataset.

## Zero-Shot Protocol

- Scalers fitted using 3500 authentic training images.
- PCA fitted exclusively on authentic training data.
- Validation and test data transformed without fitting.
- Synthetic images excluded from model fitting.
- Original dataset split assignments preserved.

## Saved Components

The fitted pipeline is stored at:

artifacts/fusion/fusion_pipeline.joblib

It contains the semantic scaler, forensic scaler,
feature group weights and PCA transformer.

## Output Features

The fused feature matrices and image manifests
are stored in features_cache/fusion/.

## Validation

- Semantic and forensic image alignment.
- Feature dimensions and finite values.
- Training-only scaler and PCA fitting.
- Feature transformation reproducibility.
- Dataset split consistency.
- Single-image transformation support.

## Limitations

PCA preserves statistical variance rather than
guaranteeing preservation of discriminative
forensic information.

Feature group balancing and 95 percent variance
retention are fixed initial design choices.

Their effectiveness will be assessed during
comparative evaluation without tuning on test data.

## Results

Actual reduced feature dimensions and explained
variance are recorded in:

results/metrics/fusion_summary.json

![PCA Explained Variance](../results/figures/pca_explained_variance.png)
