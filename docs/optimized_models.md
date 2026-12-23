# Module 20 - Optimized Model Training

## Objective

Investigate authentic-only anomaly detection using
expanded training data and transformation-aware
semantic and forensic feature weighting.

## Training and Calibration

- Training images: 12,400
- Validation images: 2,030
- Calibration images: 1,418
- Validation audit images: 612
- Calibration parents: 490
- Validation audit parents: 210
- Target false positive rate: 5%

Calibration and validation audit groups are separated
at the original parent-image level.

## Candidate Models

Five Isolation Forest candidates were trained:

1. Semantic-only
2. Forensic-only
3. Equal feature fusion
4. Semantic-dominant fusion
5. Stability-aware fusion

The stability-aware candidate was predefined as the
primary experimental model.

## Stability-Aware Feature Weighting

Training-derived semantic drift: 0.06926

Training-derived forensic drift: 0.43540

Learned semantic group share: 80.28%

Learned forensic group share: 19.72%

The weighting mechanism assigns greater importance
to features with lower transformation sensitivity.

## Validation Audit Results

| Model | PCA Dimensions | Image-Policy FPR | Parent-Calibrated Policy FPR |
|---|---:|---:|---:|
| Semantic-only | 302 | 5.56% | 4.08% |
| Forensic-only | 26 | 3.10% | 1.47% |
| Equal Fusion | 301 | 5.88% | 2.12% |
| Semantic-Dominant | 324 | 5.07% | 3.43% |
| Stability-Aware | 320 | 2.12% | 1.80% |

The stability-aware model retained approximately
95.07% of weighted training feature variance.

## Stability-Aware Thresholds

Image-level threshold: 0.4649595172288964

Parent-calibrated threshold: 0.4689317007604257

## Experimental Integrity

- Training uses authentic-source images only.
- Calibration uses authentic-source images only.
- No synthetic images used for candidate selection.
- No test data used during this optimization stage.
- Original model artifacts remain unchanged.
- All five candidate models are stored separately.
- All 213 automated tests passed.

## Limitations

The validation audit contains authentic-source images
only. These results quantify false-positive behavior,
not overall AI-generation detection effectiveness.

Independent synthetic-image recall, accuracy, F1-score
and ROC-AUC must be assessed before deployment.

## Model Comparison Dashboard

![Model Comparison](../results/figures/optimized_models/candidate_comparison.png)