# VeriVision AI - System Architecture

## Research Title

Zero-Shot Detection of AI-Generated Images
from Unknown Generative Models Using Semantic
and Forensic Feature Fusion.

## Architecture

```mermaid
flowchart TD
    A[User Interface] --> B[FastAPI Backend]
    B --> C[Image Validation and Preprocessing]
    C --> D[DINOv2 Semantic Features]
    C --> E[Forensic Feature Extraction]
    D --> F[Feature Normalization and Fusion]
    E --> F
    F --> G[PCA]
    G --> H[Isolation Forest]
    H --> I[Anomaly Score]
    I --> J{Score Exceeds Threshold?}
    J -->|Yes| K[Potentially AI-generated]
    J -->|No| L[Likely Authentic]
    K --> M[Results Dashboard]
    L --> M
    C --> N[Forensic Diagnostic Maps]
    H --> O[Model Sensitivity Analysis]
    N --> P[Optional Explanation Dashboard]
    O --> P
    P --> M
```

## Semantic Feature Extraction

A frozen pretrained DINOv2 Vision Transformer
extracts 384-dimensional semantic embeddings.

## Forensic Feature Extraction

A 72-dimensional representation is constructed
using frequency analysis, noise residuals,
compression statistics and local texture.

## Feature Fusion

Semantic and forensic features are normalized
and balanced before fusion.

The combined 456-dimensional feature vector
is reduced to 284 dimensions using PCA.

## Anomaly Detection

An Isolation Forest is trained exclusively
on authentic images.

The detection threshold is calibrated using
authentic validation images.

## Prediction

An image exceeding the calibrated anomaly
threshold is classified as potentially
AI-generated.

Otherwise, it is classified as likely authentic.

## Explainability

Forensic diagnostic visualizations and
occlusion-based model sensitivity analysis
support interpretation of the results.

## Backend

FastAPI provides image validation,
prediction and explanation endpoints.

## Frontend

HTML, CSS and JavaScript provide a
responsive image authentication dashboard.