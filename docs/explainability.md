# Module 11 - Explainable AI

## Objective

Provide visual and numerical explanations for
VeriVision AI image predictions.

## Implemented Methods

### Noise Residual Visualization

A Gaussian-smoothed grayscale image is subtracted
from the original grayscale analysis image.

The residual magnitude highlights high-frequency
image variations.

### Frequency Spectrum

The Fast Fourier Transform is used to visualize
the spatial frequency distribution of the image.

### Patch-Level Forensic Heatmap

The image residual is divided into an 8 x 8 grid.

Root mean square residual energy is calculated
for each image region.

### Occlusion Sensitivity

The analysis reference image is divided into
a 3 x 3 grid.

Each region is independently replaced by its
mean RGB color.

The frozen prediction pipeline is applied to
each modified image.

The difference between the reference anomaly
score and masked anomaly score is calculated.

Positive values indicate that masking the region
reduced the anomaly score.

Negative values indicate that masking the region
increased the anomaly score.

### Feature Group Sensitivity

Cached semantic and forensic feature groups are
independently replaced with their corresponding
authentic training mean.

The resulting changes in anomaly score are
measured using the frozen fusion pipeline
and Isolation Forest detector.

## Explainability Protocol

- No additional model training
- No threshold optimization
- Frozen semantic feature extractor
- Frozen feature fusion pipeline
- Frozen Isolation Forest model
- Deterministic reference sample selection
- Original input images are not modified

## Generated Outputs

Individual explanations are stored locally in:

    artifacts/explanations/

Numerical explanation reports are stored in:

    results/metrics/explainability/

Comparative figures are stored in:

    results/figures/explainability/

## Usage

Explain an authentic validation image:

    python -m scripts.explain_image --validation-sample

Explain a synthetic test image:

    python -m scripts.explain_image --synthetic-sample

Explain a custom image:

    python -m scripts.explain_image --image "path/to/image.jpg"

Generate comparative visualization:

    python -m scripts.visualize_explainability

Run automated tests:

    python -m pytest tests -v

## Limitations

Forensic diagnostic maps do not establish
AI-generated origin or manipulated regions.

The noise residual is an image-detail diagnostic,
not an isolated estimate of camera sensor noise.

The analysis reference is converted to PNG and
limited to a maximum side length of 1024 pixels.

The reference anomaly score can differ from the
original image score because of preprocessing.

Region masking can introduce artificial image
boundaries and distribution changes.

Feature group replacement is a sensitivity
experiment, not an additive attribution method.

Cached feature group analysis is available only
for images represented in the existing feature cache.

The comparative visualization covers two fixed
examples and does not establish population-level
performance.