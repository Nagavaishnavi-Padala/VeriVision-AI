# Module 08 - Image Prediction Pipeline

## Objective

Implement a complete inference pipeline for
detecting potentially AI-generated images.

## Supported Image Formats

- JPEG
- PNG
- WEBP

## Input Validation

- File existence verification.
- Maximum file size: 25 MiB.
- Maximum pixel count: 40 million.
- Minimum image dimension: 32 pixels.
- Image integrity verification.
- Animated image rejection.

## Prediction Architecture

1. Validate the input image.
2. Extract 384 semantic features using frozen DINOv2.
3. Extract 72 handcrafted forensic features.
4. Apply saved feature normalization and weighting.
5. Perform PCA transformation to 284 dimensions.
6. Calculate the Isolation Forest anomaly score.
7. Compare the score against the calibrated threshold.

## Saved Components

- artifacts/fusion/fusion_pipeline.joblib
- artifacts/anomaly/isolation_forest.joblib
- artifacts/anomaly/threshold.json

Model and feature extractor integrity are checked
before prediction.

## Prediction Labels

- 0: Likely authentic.
- 1: Potentially AI-generated.

Anomaly scores above the calibrated threshold
are flagged as anomalous.

## Command-Line Usage

Predict an authentic validation sample:

python -m scripts.predict_image --validation-sample

Predict a user-provided image:

python -m scripts.predict_image --image "path/to/image.jpg"

Save the prediction as JSON:

python -m scripts.predict_image --validation-sample --output results/metrics/prediction_smoke_test.json

## Testing

- Valid and invalid image handling.
- Model artifact compatibility.
- Semantic feature consistency.
- Forensic feature consistency.
- PCA feature consistency.
- Anomaly score verification.
- End-to-end prediction.

## Limitations

A high anomaly score indicates deviation from
authentic training image characteristics.

The anomaly score is not a calibrated probability
of AI generation.

The system may incorrectly flag authentic images
or fail to identify some AI-generated images.

Final detection performance is measured separately
on held-out evaluation datasets.

## Results

The initial integration prediction is saved in:

results/metrics/prediction_smoke_test.json
