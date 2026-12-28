
# VeriVision AI - Experimental Website

## Module 22

The website integrates the original research baseline
and 12 alternative anomaly detection models.

## Features

- Image upload and preview.
- Support for JPEG, PNG and WebP.
- Maximum upload size of 25 MiB.
- Selection between 13 detection models.
- Anomaly score and threshold visualization.
- Dynamic score scales for experimental detectors.
- Forensic explanation for the original fusion model.
- Downloadable JSON analysis reports.
- Downloadable forensic dashboards.
- Updated research performance and limitations.

## API Endpoints

| Endpoint | Purpose |
|---|---|
| GET /api/health | Backend health |
| GET /api/models | Available detection models |
| POST /api/predict | Image prediction |
| POST /api/explain | Baseline forensic explanation |
| GET /app/ | Website interface |

## Digital Image Limitations

The detectors were primarily trained using authentic
photographic images.

Human-created diagrams, screenshots, illustrations,
digital artwork and edited images may be classified
as anomalous because their characteristics differ
from natural photographs.

A manually created Canva architecture diagram was
evaluated using all 13 available website models.

Three semantic-only detectors reported no anomaly,
while the remaining ten detectors reported anomalies.

This single observation does not establish general
performance on digital artwork.

An anomaly does not necessarily indicate AI generation.
Similarly, the absence of an anomaly does not establish
image authenticity.

## Functional Testing

All available models are checked using existing
pilot images.

Functional integration testing does not establish
detection accuracy or independent generalization.

## Deployment Status

The application is an academic research prototype.

No evaluated model is approved for reliable
real-world image authentication.

Manual verification remains necessary.
