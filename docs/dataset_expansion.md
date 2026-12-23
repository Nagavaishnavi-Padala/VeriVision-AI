
# Module 18 - Authentic Dataset Expansion and Augmentation

## Objective

Improve the diversity of authentic training data and
represent common image post-processing conditions.

## Motivation

Module 17 identified significant sensitivity to JPEG
compression, Gaussian blur, Gaussian noise and resizing.

The semantic-only experimental detector achieved
84.375% diagnostic accuracy, compared with 50%
for the existing fused detector.

## Dataset Sources

The original authentic training and validation datasets
are retained.

Additional verified authentic photographs can be supplied
through the local additional dataset directory.

Diagnostic and existing test photographs are excluded.

## Augmentation Techniques

- JPEG compression
- Social media processing simulation
- Gaussian blur
- Gaussian noise
- Resolution reduction
- Brightness adjustment
- PNG conversion

Two transformations are attempted per original image.

## Data Integrity

Original images are preserved.

Original images and their augmented versions remain
within the same dataset split.

Exact file duplicates and exact decoded pixel duplicates
are rejected.

## Results

Actual dataset counts and augmentation distributions
are recorded in:

- results/metrics/dataset_expansion/dataset_expansion_summary.json
- results/metrics/dataset_expansion/augmentation_distribution.csv

## Dashboard

![Dataset Expansion](../results/figures/dataset_expansion/dataset_expansion_dashboard.png)

## Limitations

Augmentation does not introduce new independent scenes
or camera sources.

Exact duplicate checks do not guarantee detection of
all near-duplicate images.

Social media processing is simulated and does not
exactly reproduce WhatsApp compression.

Additional photographs must have verified authentic
provenance.

The deployed model remains unchanged.

## Next Module

Module 19 - Feature and Fusion Optimization.
