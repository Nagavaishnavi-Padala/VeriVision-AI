# VeriVision AI - Deployment Guide

## Release

Version: 1.0.0

Deployment type: Local academic prototype

## System Requirements

Recommended demonstration environment:

- Windows 10 or Windows 11
- Python 3.11.9
- 16 GB RAM
- NVIDIA CUDA-compatible GPU recommended
- Sufficient storage for model artifacts and dependencies

CPU inference may be used but can be slower.

## Clone the Repository

```cmd
git clone https://github.com/Nagavaishnavi-Padala/VeriVision-AI.git
cd VeriVision-AI
```

## Create a Virtual Environment

```cmd
py -3.11 -m venv venv
venv\Scripts\activate
python -m pip install --upgrade pip
```

## Install Dependencies

The requirements file records the development
environment, including the PyTorch CUDA build.

Install the appropriate PyTorch and torchvision
versions using the official PyTorch package index
for the target hardware.

Then install the remaining compatible dependencies
from requirements.txt.

Verify the environment using:

```cmd
python -m pip check
```

## Restore Model Artifacts

The trained model files are not stored in GitHub.

Obtain the verified release backup from the
project developer.

Restore the backed-up artifacts and configurations
to their original relative paths.

Only load trusted model artifacts.

The required trained artifacts include:

- artifacts/anomaly/isolation_forest.joblib
- artifacts/fusion/fusion_pipeline.joblib

The pretrained DINOv2 model must be available
through the Hugging Face cache or downloaded
during initial setup.

## Start the Application

```cmd
python -m uvicorn backend.app:app --host 127.0.0.1 --port 8000
```

Open:

http://127.0.0.1:8000/app/

## Windows Launcher

The original development laptop can launch
the application using start_verivision.bat.

The launcher contains development-specific
D-drive paths that must be adjusted when
using another computer.

## API Documentation

http://127.0.0.1:8000/docs

## Backup

```cmd
python -m scripts.backup_release
```

## Release Verification

```cmd
python -m scripts.verify_release
```

## Security

The application is intended for local
academic demonstrations.

Public deployment requires authentication,
HTTPS, rate limiting, resource controls,
upload restrictions and additional security testing.