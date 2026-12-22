
# Module 16 - Real-World Diagnostic Evaluation

## Objective

Investigate the limitations of the existing VeriVision AI
model using real-world photographs and AI-generated images.

## Diagnostic Dataset

The diagnostic dataset contains 32 images:

| Category | Images |
|---|---:|
| Original authentic photographs | 8 |
| WhatsApp authentic photographs | 9 |
| General authentic photographs | 8 |
| ChatGPT-generated images | 7 |
| Total | 32 |

The dataset contains 25 authentic and 7 synthetic images.

## Evaluation Results

| Metric | Result |
|---|---:|
| Accuracy | 50.00% |
| Balanced Accuracy | 57.71% |
| Precision | 26.32% |
| Recall | 71.43% |
| F1 Score | 38.46% |
| ROC-AUC | 55.43% |
| False Positive Rate | 56.00% |
| False Negative Rate | 28.57% |

## Confusion Matrix

- True Negatives: 11
- False Positives: 14
- False Negatives: 2
- True Positives: 5

## Category Performance

| Category | Accuracy |
|---|---:|
| Original authentic | 50.00% |
| WhatsApp authentic | 22.22% |
| General authentic | 62.50% |
| ChatGPT-generated | 71.43% |

## Identified Limitations

- High false positive rate on authentic photographs.
- Poor performance on WhatsApp photographs.
- Overlapping authentic and synthetic anomaly scores.
- Limited diversity of authentic training images is a
  possible contributing factor.
- Compression effects require controlled paired experiments.
- Threshold adjustment alone cannot guarantee separation.

## Application Improvement

The maximum supported image file size was increased
from 10 MiB to 25 MiB.

The existing pixel-count restrictions were retained.

A previously rejected 11.64 MiB authentic photograph
was successfully processed and correctly classified.

## Model Integrity

The existing trained model and feature fusion pipeline
were preserved without retraining.

Detection threshold: 0.4619608552243838

## Diagnostic Dashboard

![Diagnostic Dashboard](../results/figures/diagnostic/diagnostic_dashboard.png)

## Privacy

Personal photographs and individual prediction records
are stored locally and excluded from GitHub.

Only aggregate results and anonymized visualizations
are included in the repository.

## Experimental Limitations

The diagnostic dataset is small and imbalanced.

These results are intended for error analysis and should
not be interpreted as general detection performance.

The dataset is not an independent final evaluation set
for future model optimization.

## Next Module

Module 17 - Semantic and Forensic Feature-Level Investigation.
