# Module 14 - System Integration and Testing

## Objective

Verify the complete VeriVision AI system,
including the trained machine learning pipeline,
backend API and frontend interface.

## Integration Architecture

    User Interface
          |
    FastAPI Backend
          |
    Image Validation
          |
    Semantic and Forensic Feature Extraction
          |
    Feature Fusion and PCA
          |
    Isolation Forest
          |
    Prediction and Explainability
          |
    User Interface

## Integration Testing

The integration script verifies:

- Frontend static file availability
- Backend model readiness
- Direct pipeline and API prediction consistency
- JPEG, PNG and WebP format support
- Forensic explanation generation
- Invalid input handling
- Private model artifact access protection
- Temporary file cleanup
- Frozen model artifact integrity

## Test Samples

Ten deterministic held-out test images
are selected:

- Five authentic images
- Five synthetic images

The samples are used for system consistency
testing, not for estimating model accuracy.

## Performance Measurements

The integration script records:

- Model initialization time
- Mean prediction response time
- Median prediction response time
- Minimum and maximum response times
- Explanation generation time
- Python process RAM usage
- System CPU and RAM utilization snapshots
- PyTorch CUDA memory usage

## Automated Testing

    python -m scripts.check_system_integration

    python -m scripts.visualize_integration

    python -m pytest tests/test_system_integration.py -v

    python -m pytest tests -v

## Generated Reports

- integration_summary.json
- prediction_consistency.csv
- format_tests.csv
- error_tests.csv
- integration_dashboard.png

## Model Integrity

The trained Isolation Forest and feature
fusion pipeline are verified using SHA-256
checksums before and after integration testing.

No model retraining or threshold modification
is performed.

## Limitations

Performance measurements are specific to
the local test environment.

API timings use FastAPI TestClient and do
not include real network transfer latency.

CPU and system memory values are snapshots.
CUDA memory values describe PyTorch allocation,
not overall GPU utilization.

The integration checks are not a comprehensive
security audit or production load test.

Browser interactions require separate
manual verification.