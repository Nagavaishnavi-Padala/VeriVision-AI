# Module 09 - Model Evaluation

## Initial Benchmark

The model is evaluated on a held-out dataset
containing 1000 authentic MS COCO images and
1000 synthetic Synthbuster images.

## Evaluation Protocol

- Authentic-only model training.
- Authentic-only preprocessing fitting.
- Authentic-only threshold calibration.
- No test-based threshold optimization.
- Proposed model artifacts remain unchanged.

## Ablation Study

Three model variants are evaluated:

1. Semantic-only Isolation Forest.
2. Forensic-only Isolation Forest.
3. Proposed semantic-forensic fusion model.

The same training, validation and test assignments
are used for all variants.

## Evaluation Metrics

- Accuracy
- Precision
- Recall
- F1-score
- ROC-AUC
- Average precision
- Balanced accuracy
- False-positive rate
- Confusion matrix

## Generator-wise Evaluation

Detection rates are calculated separately for each
of the nine Synthbuster generative models.

## Format Bias Diagnostic

A diagnostic rule classifying PNG images as
synthetic is evaluated to identify potential
dataset-specific file format shortcuts.

This rule is not a genuine AI image detector.

## Controlled JPEG Experiment

All test images are re-encoded to JPEG using
quality 95 and identical chroma subsampling.

The original locked detector is evaluated without
retraining or changing its threshold.

Original source files remain unmodified.

## Limitations

File format, compression history, image content,
resolution and source differences can influence
anomaly detection results.

Common JPEG encoding does not remove all source
and compression-related differences.

This initial benchmark does not independently
establish comprehensive cross-dataset generalization.

Independent dataset evaluation will be performed
during Module 10.

## Experimental Results

Actual measured results are stored in:

results/metrics/evaluation/

![Evaluation Dashboard](../results/figures/evaluation/evaluation_dashboard.png)
