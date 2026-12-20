# Module 05 - Forensic Feature Extraction

## Objective

Extract low-level image characteristics to complement
the semantic representations obtained from DINOv2.

## Patch-Based Extraction

- Patch size: 128 x 128 pixels.
- Up to five spatially distributed patches.
- Native image resolution preserved.
- Patch positions aligned to an 8-pixel grid.
- No source image recompression.
- Small images are padded when required.

## Feature Groups

| Technique | Base Features | Aggregated Features |
|---|---:|---:|
| FFT | 8 | 16 |
| DCT | 8 | 16 |
| Noise Residual | 6 | 12 |
| Compression Artifacts | 4 | 8 |
| LBP | 10 | 20 |
| Total | 36 | 72 |

## Feature Extraction Methods

### FFT

Normalized spectral energy across eight radial
frequency bands.

### DCT

AC coefficient energy and magnitude statistics
across four frequency bands in 8 x 8 blocks.

### Noise Residual

Statistics of residuals obtained by subtracting
a Gaussian-smoothed image from the original.

### Compression Artifacts

Horizontal and vertical block-boundary difference
statistics used as compression artifact proxies.

### Local Binary Patterns

Normalized uniform LBP histogram using eight
neighbors and radius one.

## Feature Aggregation

Mean and standard deviation of patch-level
features are concatenated to form a fixed
72-dimensional feature vector.

## Dataset Feature Dimensions

| Split | Feature Matrix |
|---|---|
| Training | 3500 x 72 |
| Validation | 500 x 72 |
| Testing | 2000 x 72 |
| Total | 6000 x 72 |

## Validation

- Feature dimension verification.
- Finite value verification.
- Deterministic extraction.
- Semantic and forensic manifest alignment.
- Authentic-only training and validation.
- Checkpoint-based recovery.

## Limitations

Handcrafted forensic features can be influenced
by image format, resolution, compression and
post-processing.

Compression statistics are proxies rather
than definitive evidence of AI generation.

Patch-based sampling may miss localized artifacts.

Controlled robustness and cross-dataset evaluation
will be performed in subsequent modules.

## Results

See results/metrics/forensic_summary.json for
actual feature extraction statistics.

![Forensic Features](../results/figures/forensic_features.png)
