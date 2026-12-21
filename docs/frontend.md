# Frontend Development

VeriVision AI provides a responsive image
authentication interface using HTML, CSS
and JavaScript.

## Features

- Drag-and-drop image upload
- Image preview and metadata
- Backend connection status
- Image authentication assessment
- Anomaly score and threshold visualization
- Forensic explanation dashboard
- JSON report and PNG dashboard downloads
- Research methodology and benchmark results

## Running the Application

    python -m uvicorn backend.app:app --host 127.0.0.1 --port 8000

Website:
http://127.0.0.1:8000/app/

API documentation:
http://127.0.0.1:8000/docs

## Testing

    python -m pytest tests/test_frontend.py -v

## Limitations

The application is an academic prototype.
Anomaly scores are not probabilities of AI
generation. Model predictions and forensic
visualizations are not definitive proof of
image authenticity.