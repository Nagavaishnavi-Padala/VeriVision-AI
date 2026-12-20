# Module 04 - Semantic Feature Extraction

## Objective

Extract high-level semantic representations using a
pretrained vision transformer.

## Model Configuration

- Model: DINOv2 ViT-S/14
- Hugging Face identifier: facebook/dinov2-small
- Embedding dimension: 384
- Input resolution: 224 x 224
- Patch size: 14 x 14
- Batch size: 8
- Model weights: Frozen
- Inference device: CUDA when available

## Feature Extraction Pipeline

1. Load the original image.
2. Apply EXIF orientation correction.
3. Convert the image to RGB.
4. Resize and center crop to 224 x 224.
5. Apply model-specific normalization.
6. Perform frozen DINOv2 inference.
7. Extract the CLS token representation.
8. Save the 384-dimensional feature vector.

## Expected Feature Dimensions

| Dataset Split | Images | Feature Dimensions |
|---|---:|---:|
| Training | 3500 | 3500 x 384 |
| Validation | 500 | 500 x 384 |
| Testing | 2000 | 2000 x 384 |
| Total | 6000 | 6000 x 384 |

## Zero-Shot Protocol

DINOv2 is used as a frozen pretrained feature extractor.

No model parameters are updated using the project
dataset.

Synthetic test images are not used for anomaly detector
training, feature selection or threshold calibration.

## Resumable Extraction

Feature extraction checkpoints preserve completed
embeddings and support recovery after interruptions.

## Storage

Model weights and feature arrays are stored locally
and excluded from Git version control.

Image-to-feature alignment is maintained using
dataset manifests.

## Validation

Validation checks include feature dimensions,
finite values, feature variation, frozen model weights
and dataset split alignment.

## Limitations

Semantic embeddings capture high-level visual content
but may not independently distinguish authentic
images from AI-generated images.

Forensic features will complement semantic features
in the subsequent modules.

## Results

See results/metrics/semantic_summary.json for actual
feature extraction statistics.

![Semantic Features](../results/figures/semantic_features.png)

## Reference

Oquab et al., DINOv2: Learning Robust Visual Features
without Supervision.

https://arxiv.org/abs/2304.07193
