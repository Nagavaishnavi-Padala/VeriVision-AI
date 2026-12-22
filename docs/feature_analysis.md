
# Module 17 - Semantic and Forensic Feature-Level Investigation

## Objective

Investigate the reasons for real-world image
misclassification in the existing VeriVision AI model.

## Diagnostic Dataset

- Authentic images: 25
- AI-generated images: 7
- Total images: 32

## Feature Configurations

1. Semantic-only experimental detector.
2. Forensic-only experimental detector.
3. Existing semantic and forensic fusion detector.

Semantic features contain 384 dimensions.

Forensic features contain 72 dimensions.

Experimental detectors use StandardScaler, PCA and
Isolation Forest.

Training and threshold calibration use only the original
authentic training and validation features.

No diagnostic images are used for detector fitting or
threshold calibration.

The experimental detectors are reconstructed and are
not necessarily identical to the Module 9 detectors.

## Feature Group Investigation

Authentic training mean replacement is used to measure
the sensitivity of the existing fusion detector to
semantic and forensic feature groups.

This method does not establish causal attribution.

## Controlled Transformation Testing

Eight original authentic photographs are evaluated
under seven conditions:

- Original
- PNG reference
- JPEG quality 95
- JPEG quality 50
- Resize to 50 percent and restore
- Gaussian blur
- Gaussian noise

Original photographs are preserved.

The experiment measures paired anomaly score changes,
false positive rates and feature sensitivity.

## Results

Detailed aggregate results are available in:

- results/metrics/feature_analysis/model_comparison.csv
- results/metrics/feature_analysis/category_comparison.csv
- results/metrics/feature_analysis/feature_group_contribution.csv
- results/metrics/feature_analysis/feature_deviation.csv
- results/metrics/feature_analysis/transformation_comparison.csv

## Dashboard

![Feature Analysis Dashboard](../results/figures/feature_analysis/feature_analysis_dashboard.png)

## Model Integrity

The deployed model, fusion pipeline and detection
threshold remain unchanged.

Experimental detectors are fitted separately.

## Privacy

Personal photographs, transformed photographs and
individual feature vectors remain local.

Only aggregate experimental results are committed.

## Limitations

The diagnostic dataset is small and imbalanced.

The transformation experiment uses eight photographs.

The simulated transformations are not exact reproductions
of WhatsApp image processing.

The forensic raw L2 distance is scale dependent and
should not be directly compared with semantic cosine
similarity.

Diagnostic results are intended for development and
error analysis rather than independent final evaluation.

## Next Module

Module 18 - Authentic Dataset Expansion and Augmentation.
