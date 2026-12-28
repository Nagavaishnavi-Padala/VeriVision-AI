# VeriVision AI

### Beyond the Visible: Intelligent Image Authentication

## Project Title

Zero-Shot Detection of AI-Generated Images from Unknown Generative Models Using Semantic and Forensic Feature Fusion.

## Overview

VeriVision AI is an academic digital image forensics project designed to detect potentially AI-generated images from previously unseen generative models.

The system integrates semantic features extracted using DINOv2 with handcrafted forensic features and employs anomaly detection trained exclusively on authentic images.

## Objectives

- Detect images from unseen generative models.
- Improve cross-model generalization.
- Integrate semantic and forensic features.
- Develop an explainable detection framework.
- Evaluate performance using public benchmark datasets.

## Technologies

- Python
- PyTorch
- DINOv2
- OpenCV
- Scikit-learn
- Isolation Forest
- FastAPI
- HTML, CSS and JavaScript

## Project Status

Under Development

## Development Progress

- [x] Module 00 - GitHub Repository Creation
- [x] Module 01 - Project Environment Setup
- [x] Module 02: Dataset Collection and Organization
- [x] Module 03 - Image Preprocessing
- [x] Module 04: Semantic Feature Extraction
- [x] Module 05 - Forensic Feature Extraction
- [x] Module 06 - Feature Fusion and Dimensionality Reduction
- [x] Module 07 - Anomaly Detection and Model Training
- [x] Module 08 - Image Prediction Pipeline
- [x] Module 09 - Model Evaluation and Comparative Analysis
- [x] Module 10 - Generalization and Robustness
- [x] Module 11 - Explainable AI
- [x] Module 12 - Backend Development
- [x] Module 13 - Frontend Development
- [x] Module 14 - System Integration and Testing
- [x] Module 15 - Deployment and Final Documentation

## Phase 2 - Model Optimization

- [x] Module 16 - Real-World Diagnostic Evaluation
- [x] Module 17 - Feature-Level Investigation
- [x] Module 18 - Authentic Dataset Expansion and Augmentation
- [x] Module 19 - Optimized Feature Extraction and Stability Analysis
- [x] Module 20 - Model Retraining and Stability-Aware Feature Fusion
- [ ] Module 21 - Independent Comparative Evaluation
- [ ] Module 22 - Improved Application Integration and Release

### Real-World Diagnostic Baseline

- Images evaluated: 32
- Accuracy: 50.00%
- Balanced accuracy: 57.71%
- False positive rate: 56.00%
- AI detection recall: 71.43%
- ROC-AUC: 55.43%

![Diagnostic Dashboard](results/figures/diagnostic/diagnostic_dashboard.png)

The diagnostic results identify limitations of the existing
model and establish a baseline for further optimization.

The maximum supported upload size is now 25 MiB.


## Institution

Department of Computer Science and Engineering

Vardhaman College of Engineering

## Purpose

Academic Major Project

## Environment Setup

### Prerequisites

- Python 3.11
- Git
- Visual Studio Code
- NVIDIA GPU with compatible drivers (recommended)

### Clone the Repository

```cmd
git clone https://github.com/Nagavaishnavi-Padala/VeriVision-AI.git
cd VeriVision-AI
```

### Create a Virtual Environment

```cmd
py -3.11 -m venv venv
venv\Scripts\activate
```

### Install Dependencies

```cmd
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

### Verify Environment

```cmd
python scripts\check_environment.py
```

### Development Environment

- Operating System: Windows 11
- Python: 3.11.9
- PyTorch: 2.11.0+cu128
- CUDA: 12.8
- GPU: NVIDIA GeForce RTX 3050
- GPU Memory: 4 GB
- RAM: 16 GB

### Project Configuration

All initial project configuration settings are maintained in
`configs/config.yaml`.

### Dataset and Model Storage

Datasets, extracted features, trained model weights and
virtual environments are excluded from GitHub.

These files will be generated or downloaded locally during
the respective development modules.

## Dataset Overview

VeriVision AI uses 6000 images for its initial
zero-shot detection experiments.

| Split | Authentic | AI-generated | Total |
|---|---:|---:|---:|
| Training | 3500 | 0 | 3500 |
| Validation | 500 | 0 | 500 |
| Testing | 1000 | 1000 | 2000 |
| Total | 5000 | 1000 | 6000 |

### Dataset Distribution

![Dataset Distribution](results/figures/dataset_distribution.png)

### Generator Distribution

![Generator Distribution](results/figures/generator_distribution.png)

For additional information, refer to
[Dataset Documentation](docs/dataset.md).

## Image Preprocessing

The preprocessing module validates image integrity,
identifies corrupt images, checks for exact pixel
duplicates and screens for cross-split near-duplicates.

Separate semantic and forensic preprocessing pipelines
preserve the information required for feature extraction.

![Preprocessing Summary](results/figures/preprocessing_summary.png)

For additional information, refer to
[Preprocessing Documentation](docs/preprocessing.md).

## Semantic Feature Extraction

VeriVision AI uses a frozen DINOv2 ViT-S/14 model
to extract 384-dimensional semantic embeddings.

The semantic feature extraction module supports
GPU inference, batch processing, resumable extraction
and feature validation.

![Semantic Features](results/figures/semantic_features.png)

For additional information, refer to
[Semantic Feature Documentation](docs/semantic_features.md).

## Forensic Feature Extraction

VeriVision AI extracts 72-dimensional handcrafted
forensic representations using FFT, DCT, noise
residual analysis, compression artifact statistics
and Local Binary Patterns.

The extraction pipeline preserves native image
resolution and supports resumable batch processing.

Semantic and forensic feature records are aligned
using the cleaned dataset manifest.

![Forensic Features](results/figures/forensic_features.png)

For additional information, refer to
[Forensic Feature Documentation](docs/forensic_features.md).

## Feature Fusion and Dimensionality Reduction

The system combines 384-dimensional semantic
embeddings and 72-dimensional forensic features
into a 456-dimensional representation.

Independent StandardScaler normalization,
feature group balancing and PCA are applied
using authentic training images only.

The trained fusion pipeline supports reproducible
feature transformation for future predictions.

![PCA Explained Variance](results/figures/pca_explained_variance.png)

For more information, refer to
[Feature Fusion Documentation](docs/feature_fusion.md).

## Anomaly Detection

VeriVision AI uses an Isolation Forest model
trained exclusively on authentic image features.

The model operates on the 284-dimensional fused
PCA representation.

Anomaly detection thresholds are calibrated
using authentic validation images without
requiring AI-generated training examples.

![Anomaly Score Distribution](results/figures/anomaly_score_distribution.png)

For additional information, refer to
[Anomaly Detection Documentation](docs/anomaly_detection.md).

## Image Prediction

VeriVision AI supports end-to-end image prediction
using the trained semantic and forensic feature
fusion pipeline and Isolation Forest detector.

### Predict an Image

```cmd
python -m scripts.predict_image --image "path/to/image.jpg"
```

The system reports the prediction label, anomaly
score, calibrated threshold, image metadata and
processing time.

For detailed instructions, refer to
[Image Prediction Documentation](docs/image_prediction.md).

## Model Evaluation

VeriVision AI is evaluated using a held-out
benchmark of 2000 authentic and synthetic images.

The evaluation includes semantic-only,
forensic-only and combined feature comparisons,
generator-wise analysis, classification metrics
and controlled JPEG experiments.

![Evaluation Dashboard](results/figures/evaluation/evaluation_dashboard.png)

Actual evaluation metrics are available in
results/metrics/evaluation/.

For additional details, see
[Model Evaluation Documentation](docs/model_evaluation.md).

## Robustness and Cross-Dataset Generalization

VeriVision AI evaluates cross-dataset generalization
using an independent subset of Tiny-GenImage.

### External Dataset Distribution

| Category | Images |
|---|---:|
| Authentic | 350 |
| Synthetic | 350 |
| Total | 700 |

The external benchmark includes seven synthetic
image generators.

### Robustness Evaluation

The system evaluates a fixed subset of 180 test
images under seven conditions:

- Original image
- Lossless PNG conversion
- JPEG compression at quality 95
- JPEG compression at quality 50
- Image resizing
- Gaussian blur
- Gaussian noise

All evaluations use the frozen feature extraction
pipeline, trained Isolation Forest model and
previously calibrated anomaly threshold.

![Robustness Dashboard](results/figures/robustness/robustness_dashboard.png)

For additional information, refer to
[Robustness Documentation](docs/robustness.md).

## Explainable AI

VeriVision AI provides visual and numerical
explanations of its image authentication results.

The explanation pipeline includes:

- Noise residual visualization
- Frequency spectrum analysis
- Patch-level forensic heatmaps
- Occlusion-based region sensitivity
- Semantic and forensic feature group analysis

### Explain an Image

    python -m scripts.explain_image --image "path/to/image.jpg"

### Comparative Explanation

![Explanation Comparison](results/figures/explainability/explanation_comparison.png)

The visualizations describe suspicious image
characteristics and model sensitivity without
providing definitive evidence of AI generation.

For additional information, refer to
[Explainability Documentation](docs/explainability.md).

## Backend Development

VeriVision AI provides a REST API using FastAPI
and Uvicorn.

The backend supports validated image uploads,
model predictions, forensic explanations,
structured responses and error handling.

### Start the Backend

    python -m uvicorn backend.app:app --host 127.0.0.1 --port 8000

### API Documentation

http://127.0.0.1:8000/docs

### Available Endpoints

| Method | Endpoint | Description |
|---|---|---|
| GET | /api/health | Model status |
| POST | /api/predict | Image prediction |
| POST | /api/explain | Image explanation |

For additional information, refer to
[Backend Documentation](docs/backend.md).

## Frontend Website

VeriVision AI provides a responsive web interface
using HTML, CSS and JavaScript.

The interface integrates with the FastAPI backend
and supports image uploads, authentication results,
anomaly scores, forensic explanations and
downloadable analysis reports.

### Run VeriVision AI

    python -m uvicorn backend.app:app --host 127.0.0.1 --port 8000

### Website

http://127.0.0.1:8000/app/

### API Documentation

http://127.0.0.1:8000/docs

For additional information, refer to
[Frontend Documentation](docs/frontend.md).

## System Integration and Testing

The complete VeriVision AI pipeline is tested
for consistency between direct model inference
and backend API predictions.

Integration testing covers image formats,
explainability, invalid inputs, resource
measurements and model artifact integrity.

### Integration Dashboard

![System Integration Dashboard](results/figures/integration/integration_dashboard.png)

### Run Integration Tests

    python -m scripts.check_system_integration

    python -m scripts.visualize_integration

    python -m pytest tests -v

For further details, refer to
[System Integration Documentation](docs/integration.md).

## Release v1.0.0

VeriVision AI is a complete academic prototype
for zero-shot, anomaly-based image authentication.

The system combines semantic and forensic features
with authentic-only anomaly detector training.

### Quick Start

On the original Windows development environment,
double-click:

    start_verivision.bat

Alternatively:

    python -m uvicorn backend.app:app --host 127.0.0.1 --port 8000

Website:

http://127.0.0.1:8000/app/

### Project Documentation

- [System Architecture](docs/architecture.md)
- [Deployment Guide](docs/deployment.md)
- [User Manual](docs/user_manual.md)
- [Troubleshooting Guide](docs/troubleshooting.md)
- [Final Experimental Results](docs/final_results.md)
- [Backend Documentation](docs/backend.md)
- [Frontend Documentation](docs/frontend.md)
- [System Integration](docs/integration.md)

### Release Verification

    python -m scripts.verify_release
    python -m pytest tests -v

### Research Disclaimer

VeriVision AI is an academic research prototype.

Anomaly scores are not calibrated probabilities
of AI generation.

The system has limitations in detection accuracy,
cross-dataset generalization and robustness.

Predictions must not be treated as definitive
evidence of image authenticity.

### Project Status

All 16 development modules implemented.

Version: 1.0.0

### Feature-Level Investigation

The existing detector is investigated using semantic-only,
forensic-only and fused feature configurations.

Controlled transformations measure the effects of
compression, resizing, blur and noise on authentic
photographs.

![Feature Analysis Dashboard](results/figures/feature_analysis/feature_analysis_dashboard.png)

Detailed results are available in
[Module 17 Documentation](docs/feature_analysis.md).

### Authentic Dataset Expansion

The authentic training and validation datasets are
expanded using controlled image transformations.

The augmentation pipeline prioritizes compression,
resizing, blur and noise based on Module 17 findings.

Original photographs and their transformed versions
remain in the same dataset split.

![Dataset Expansion Dashboard](results/figures/dataset_expansion/dataset_expansion_dashboard.png)

See [Dataset Expansion Documentation](docs/dataset_expansion.md).

## Optimized Feature Extraction

The expanded authentic-source dataset contains 14,430
images represented by 384-dimensional semantic features
and 72-dimensional forensic features.

Transformation stability experiments indicate that
semantic features are more stable than forensic
features under compression, resizing, blur, noise
and simulated social media processing.

![Feature Stability](results/figures/optimized_features/transformation_stability.png)

For additional details, refer to
[Optimized Feature Documentation](docs/optimized_features.md).

## Stability-Aware Model Optimization

VeriVision AI incorporates stability-aware feature
weighting to reduce sensitivity to ordinary image
transformations.

The primary optimized candidate uses training-derived
semantic and forensic group weights of approximately
80.28% and 19.72%, respectively.

The model achieved a 2.12% false-positive rate on a
separate authentic validation audit containing
612 images.

These preliminary results require independent
evaluation on both authentic and synthetic images.

![Optimized Model Comparison](results/figures/optimized_models/candidate_comparison.png)

For further details, refer to
[Optimized Model Documentation](docs/optimized_models.md).


# VeriVision AI

### Beyond the Visible: Intelligent Image Authentication

Zero-Shot Detection of AI-Generated Images from Unknown
Generative Models Using Semantic and Forensic Feature Fusion.

## Project Overview

VeriVision AI is an experimental image authentication
system that investigates authentic-only anomaly detection
for identifying potentially AI-generated images.

The project combines semantic intelligence and digital
image forensics without using synthetic images to train
the anomaly detectors.

## System Architecture

Image Upload
    -> Image Validation
    -> Semantic and Forensic Feature Extraction
    -> Feature Normalization and Fusion
    -> PCA Dimensionality Reduction
    -> Anomaly Detection
    -> Assessment and Forensic Explanation

## Technologies

- Python 3.11
- PyTorch
- DINOv2 Vision Transformer
- OpenCV
- NumPy and Pandas
- Scikit-learn
- FastAPI
- HTML, CSS and JavaScript

## Features

- Image upload and preview
- JPEG, PNG and WebP support
- 25 MiB maximum upload size
- 13 selectable detection models
- Authentic-only anomaly detector training
- Dynamic anomaly score visualization
- Forensic explanation for the original fusion detector
- Downloadable analysis reports
- Downloadable forensic dashboards

## Detection Algorithms

- Isolation Forest
- One-Class SVM
- K-Nearest Neighbors
- Regularized Mahalanobis Distance

Alternative detectors use semantic-only, forensic-only
or fused feature representations.

## Datasets

- MS COCO
- Open Images
- Synthbuster
- Tiny-GenImage
- Small manually collected pilot dataset

The expanded authentic dataset contains 5000 original
images and 9430 augmented images.

## Initial Benchmark Results

| Model | Accuracy | AI Recall | ROC-AUC |
|---|---:|---:|---:|
| Semantic only | 67.60% | 40.90% | 87.50% |
| Forensic only | 52.60% | 10.30% | 60.87% |
| Proposed fusion | 59.25% | 24.20% | 80.46% |

The original fusion model achieved 57.14% accuracy
and 58.61% ROC-AUC on the external Tiny-GenImage subset.

## Extended Investigation

The project evaluated alternative feature representations,
dataset expansion, image augmentation, stability-aware
fusion and alternative anomaly detection algorithms.

KNN semantic achieved 90.47% ROC-AUC on the reused
COCO/Synthbuster development benchmark.

However, none of the 15 compared models detected the
AI-generated images in the final small pilot dataset.

These findings demonstrate limitations in sensitivity
and cross-dataset generalization.

## Explainability

The original fusion detector supports:

- Noise residual visualization
- Frequency spectrum analysis
- Local residual energy visualization
- Occlusion-based model sensitivity

These visualizations do not establish the location
of AI-generated or manipulated regions.

## Running the Application

For the configured local Windows environment, run:

    start_verivision_v2.bat

Open:

    http://127.0.0.1:8001/app/

API documentation:

    http://127.0.0.1:8001/docs

The trained model artifacts, Python environment and
required DINOv2 weights must be available locally.

Large datasets, feature caches and trained model
artifacts are excluded from the GitHub repository.

## Testing

Run:

    python -m pytest tests -q

Functional testing verifies software behavior and
does not establish reliable detection accuracy.

## Limitations

- Limited generalization to unseen generators.
- Low AI detection recall on the final pilot.
- Sensitivity to image post-processing.
- Potential dataset and image-format confounding.
- Human-created digital designs may trigger anomalies.
- Anomaly scores are not probabilities.
- No evaluated detector is approved for reliable
  real-world deployment.

## Release

Version 2.0.0 - Academic Research Prototype

## Institution

Department of Computer Science and Engineering

Vardhaman College of Engineering, Hyderabad, India.

## Disclaimer

VeriVision AI is intended for academic research
and experimental demonstration.

An anomaly does not prove AI generation.
The absence of an anomaly does not prove authenticity.
Manual verification remains necessary.
