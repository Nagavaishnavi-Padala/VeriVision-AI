# Module 03 - Image Preprocessing

## Objective

Prepare valid image inputs for semantic and forensic
feature extraction while preserving original files.

## Image Validation

- File integrity verification using SHA-256.
- Image decoding and corruption detection.
- Image format and channel inspection.
- Minimum image dimension of 32 pixels.

## Duplicate Detection

- Exact file duplicates checked during Module 02.
- Exact decoded pixel duplicates checked using SHA-256.
- Cross-split near-duplicate candidates identified using
  perceptual hashing and Hamming distance.
- Perceptual hash distance threshold: 4.
- Test images prioritized over validation and training
  when resolving overlapping image candidates.

## Semantic Preprocessing

- EXIF orientation correction.
- RGB conversion.
- Aspect-ratio-preserving resize and center crop.
- Target resolution: 224 x 224.
- Model normalization will be implemented in Module 04.

## Forensic Preprocessing

- Decode images at their native resolution.
- Convert decoded pixels to RGB.
- Preserve original source files and compression data.
- Avoid overwriting or recompressing source images.

## Output Files

- data/splits/clean_train.csv
- data/splits/clean_validation.csv
- data/splits/clean_test.csv
- data/splits/clean_manifest.csv

## Validation

Unit tests verify resizing, RGB conversion, native
resolution preservation, image metadata, corruption
detection and source file preservation.

## Limitations

Perceptual hashing is a heuristic for identifying
possible near-duplicates. It does not guarantee
complete detection of all similar images.

Potential cross-split near-duplicates are conservatively
excluded from lower-priority splits.

All exclusions are documented in the preprocessing audit.

## Results

See results/metrics/preprocessing_summary.json for
actual accepted and rejected image counts.

![Preprocessing Summary](../results/figures/preprocessing_summary.png)
