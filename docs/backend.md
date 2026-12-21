# Module 12 - FastAPI Backend Development

## Objective

Develop a REST API connecting the VeriVision AI
image authentication model with the web application.

## Technologies

- FastAPI
- Uvicorn
- Python
- Pillow
- HTTPX
- PyTorch
- Scikit-learn

## API Endpoints

| Method | Endpoint | Purpose |
|---|---|---|
| GET | / | Application information |
| GET | /api/health | Model readiness |
| POST | /api/predict | Image prediction |
| POST | /api/explain | Prediction and visual explanation |

## Image Validation

The backend supports JPEG, PNG and WebP images.

Input restrictions:

- Maximum file size: 10 MiB
- Minimum image dimension: 32 pixels
- Maximum image resolution: 40 million pixels
- Animated images are not supported
- Invalid and corrupted images are rejected

Image formats are detected from file contents
instead of relying solely on file extensions.

## Model Integration

The trained DINOv2 semantic feature extractor,
forensic feature extractor, fusion pipeline
and Isolation Forest detector are initialized
during application startup.

The existing anomaly threshold is preserved.

Only one inference request is processed at a
time to limit resource usage.

## Prediction Response

The prediction API returns:

- Prediction label
- Anomaly score
- Threshold
- Threshold margin
- Image metadata
- Processing time
- Interpretation disclaimer

## Explanation Response

The explanation API returns:

- Original prediction
- Noise residual statistics
- Patch energy values
- Nine-region occlusion sensitivity analysis
- Base64-encoded PNG explanation dashboard

Cached feature group replacement analysis is
not performed for uploaded API images.

## Data Handling

Uploaded files use controlled temporary filenames.

Temporary uploads and explanation images are
removed when normal request processing completes.

## Error Handling

| HTTP Status | Meaning |
|---|---|
| 200 | Successful request |
| 400 | Empty, invalid or corrupted image |
| 413 | File size or resolution exceeds limit |
| 415 | Unsupported image format |
| 422 | Invalid image dimensions or missing file |
| 500 | Internal processing error |
| 503 | Model unavailable or busy |

## Run the Backend

    python -m uvicorn backend.app:app --host 127.0.0.1 --port 8000

## API Documentation

http://127.0.0.1:8000/docs

## Testing

    python -m scripts.check_backend
    python -m pytest tests/test_backend.py -v
    python -m pytest tests -v

## Limitations

The backend is designed for local academic
demonstration.

It does not currently implement public-facing
authentication, rate limiting or HTTPS.

The application validates upload size after
multipart parsing. Public deployment requires
additional request-body size controls.

Anomaly scores are not calibrated probabilities
of AI generation.