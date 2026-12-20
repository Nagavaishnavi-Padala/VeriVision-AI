# Module 07 - Anomaly Detection and Model Training

## Objective

Train a one-class anomaly detector to identify
images that deviate from authentic image
feature distributions.

## Model Configuration

- Algorithm: Isolation Forest
- Input dimensions: 284
- Number of estimators: 200
- Maximum samples per tree: 256
- Maximum features: 1.0
- Contamination: Auto
- Random seed: 42

## Training Protocol

The Isolation Forest model is fitted exclusively
using 3500 authentic training images.

No AI-generated images are used for model
training or threshold calibration.

## Anomaly Score

The negative of the Isolation Forest score_samples
output is used as the anomaly score.

Higher scores indicate stronger deviation from
the learned authentic feature distribution.

## Threshold Calibration

The detection threshold is obtained from an
ordered statistic of the anomaly scores of
500 authentic validation images.

The target false-positive rate is 5 percent.

The calibration rank is calculated as:

ceil((n + 1) * (1 - alpha))

where n is the number of validation images and
alpha is the target false-positive rate.

## Prediction Rule

- Score at or below threshold: likely authentic.
- Score above threshold: anomalous and potentially
  AI-generated.

## Saved Artifacts

- artifacts/anomaly/isolation_forest.joblib
- artifacts/anomaly/threshold.json

The fusion pipeline from Module 06 is required
to transform incoming image features.

## Validation

- Authentic-only training.
- Authentic-only threshold calibration.
- Model training reproducibility.
- Finite anomaly scores.
- Correct threshold calculation.
- Single-image prediction support.
- Artifact integrity verification.

## Test Data Isolation

The 2000 test images remain reserved for
subsequent model evaluation.

## Limitations

An anomaly score is not a calibrated probability
of AI generation.

Authentic images from unfamiliar distributions
may also receive high anomaly scores.

The validation false-positive rate does not
guarantee equivalent performance on unseen data.

## Results

Actual training and threshold calibration results
are recorded in:

results/metrics/anomaly_summary.json

![Anomaly Distribution](../results/figures/anomaly_score_distribution.png)
