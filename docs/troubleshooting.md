# Troubleshooting Guide

## Virtual Environment Not Found

Create or activate the Python 3.11 environment.

```cmd
venv\Scripts\activate
```

## Missing Model Artifacts

Restore the trained Isolation Forest and
fusion pipeline from the verified backup.

## CUDA Out of Memory

Close other GPU-intensive applications.

Stop any duplicate VeriVision AI servers.

Use a single Uvicorn worker.

CPU inference can be considered if supported
by the current device configuration.

## DINOv2 Model Loading Failure

Check internet connectivity and the configured
Hugging Face model cache.

Ensure the pretrained model is available.

## Port 8000 Already in Use

Check the process using the port:

```cmd
netstat -ano | findstr :8000
```

Stop the previous server if it belongs
to the current application.

Alternatively, launch using another port.

## Backend Offline

Ensure that Uvicorn is running and the
application startup has completed.

Check:

http://127.0.0.1:8000/api/health

## Unsupported Image

Use JPEG, PNG or WebP images.

Ensure the file does not exceed 10 MiB
and is not corrupted.

## Explanation Generation Is Slow

Explanation generation requires multiple
model inference operations.

Wait until processing completes.

## Incorrect Classification

Anomaly detection is not perfect.

Incorrect classifications are a known
research limitation and do not necessarily
indicate a software integration error.

## Failed Tests

Run:

```cmd
python -m pytest tests -v
```

Inspect the failing test and its traceback.

Do not modify the trained model or threshold
solely to make a test pass.