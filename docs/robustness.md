# Module 10 - Robustness and Cross-Dataset Generalization

## Objective

Evaluate the generalization capability and robustness
of the trained VeriVision AI anomaly detector.

## External Dataset

A community-provided subset of GenImage called
Tiny-GenImage is used for independent evaluation.

| Generator | Label | Selected Images |
|---|---|---:|
| Authentic | 0 | 350 |
| ADM | 1 | 50 |
| BigGAN | 1 | 50 |
| GLIDE | 1 | 50 |
| Midjourney | 1 | 50 |
| Stable Diffusion 1.5 | 1 | 50 |
| VQDM | 1 | 50 |
| Wukong | 1 | 50 |
| Total | | 700 |

Stable Diffusion 1.4 is absent from the downloaded
validation split. Therefore, seven synthetic
generators are included in the external benchmark.

## Cross-Dataset Evaluation

Two evaluation conditions are considered:

- Original images
- JPEG conversion at quality 95

Total external images: 700

Total external predictions: 1400

## Robustness Evaluation

A fixed subset of the original test dataset is used.

- Authentic images: 90
- Synthetic images: 90
- Total images: 180

| Transformation | Configuration |
|---|---|
| Original | No transformation |
| PNG reference | Lossless conversion |
| JPEG compression | Quality 95 |
| JPEG compression | Quality 50 |
| Resizing | 50% downsampling and restoration |
| Gaussian blur | Radius 2 |
| Gaussian noise | Standard deviation 5 |

Total robustness predictions: 1260

## Evaluation Protocol

- Authentic-only model training
- Authentic-only threshold calibration
- Frozen DINOv2 model
- Frozen feature fusion pipeline
- Frozen Isolation Forest detector
- No threshold optimization using test data
- Exact file duplicate exclusion

## Evaluation Metrics

- Accuracy
- Precision
- Recall
- F1-score
- ROC-AUC
- False positive rate
- Specificity
- Generator-wise detection rate

## Generated Outputs

Evaluation metrics are stored in:

    results/metrics/robustness/

Visualizations are stored in:

    results/figures/robustness/

## Limitations

The external benchmark is a sampled community subset,
not the complete official GenImage benchmark.

Some generator families overlap with the original
Synthbuster dataset.

Near-duplicate independence has not been established
for the external benchmark.

Image resolution, content distribution, compression
history and dataset bias may influence performance.

JPEG conversion controls the final file format but
does not remove previous compression artifacts.

Anomaly predictions do not provide definitive proof
of AI generation.

## Reproduction

    python -m scripts.prepare_external_dataset
    python -m scripts.evaluate_external_dataset
    python -m scripts.evaluate_robustness
    python -m scripts.visualize_robustness
    python -m pytest tests -v

## References

Official GenImage Dataset:
https://github.com/GenImage-Dataset/GenImage

Tiny-GenImage:
https://huggingface.co/datasets/TheKernel01/Tiny-GenImage