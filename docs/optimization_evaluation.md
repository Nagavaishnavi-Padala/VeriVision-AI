# Module 21 Part 1 - Optimized Model Evaluation

## Evaluation Datasets

- COCO and Synthbuster: 2,000 images
- Tiny-GenImage: 700 images
- Diagnostic dataset: 32 images
- Controlled JPEG benchmark: 2,000 paired images

The datasets were previously examined during model
development and are treated as comparative benchmarks,
not completely fresh independent evaluation data.

## Comparative Results

| Dataset | Model | Accuracy | ROC-AUC | AI Recall | FPR |
|---|---|---:|---:|---:|---:|
| COCO/Synthbuster | Original | 59.25% | 80.46% | 24.20% | 5.70% |
| COCO/Synthbuster | Stability-aware | 54.95% | 86.11% | 11.70% | 1.80% |
| Tiny-GenImage | Original | 57.14% | 58.61% | 38.86% | 24.57% |
| Tiny-GenImage | Stability-aware | 51.86% | 51.21% | 20.57% | 16.86% |
| Diagnostic | Original | 50.00% | 55.43% | 71.43% | 56.00% |
| Diagnostic | Stability-aware | 78.13% | 56.57% | 0.00% | 0.00% |

## WhatsApp Image Performance

The original model correctly recognized 2 out of 9
authentic WhatsApp images.

The stability-aware model correctly recognized all
9 authentic WhatsApp images in the diagnostic sample.

## Important Limitation

Although authentic image recognition improved,
synthetic image recall decreased substantially.

The optimized stability-aware detector classified
all seven synthetic diagnostic images as authentic.

The higher diagnostic accuracy therefore does not
represent improved balanced detection performance.

Additional controlled experiments are required to
investigate the sensitivity-specificity trade-off
before deploying an optimized model.

## Experimental Integrity

- No model retraining during evaluation.
- No threshold tuning during evaluation.
- Original and optimized model artifacts unchanged.
- All 223 automated tests passed.

## Evaluation Dashboard

![Evaluation Comparison](../results/figures/optimization_evaluation/evaluation_comparison.png)