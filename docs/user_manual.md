# VeriVision AI - User Manual

## Introduction

VeriVision AI is an anomaly-based image
authentication system that combines semantic
and forensic image features.

## Launching the Application

Double-click start_verivision.bat.

Wait until the application startup completes.

Open http://127.0.0.1:8000/app/

## Uploading an Image

1. Navigate to Image Analysis.
2. Click Browse Files or drag and drop an image.
3. Verify the selected image preview.

Supported formats:

- JPEG
- PNG
- WebP

Maximum upload size: 25 MiB.

## Image Analysis

Click Analyze Image.

The system displays:

- Authentication assessment
- Anomaly score
- Detection threshold
- Threshold margin
- Processing time
- Image metadata

## Understanding the Results

Likely authentic:

The anomaly score is less than or equal
to the calibrated detection threshold.

Potentially AI-generated:

The anomaly score exceeds the calibrated
detection threshold.

Neither result is definitive proof of
image authenticity or AI generation.

## Forensic Explanation

Click Analyze with Explanation.

The dashboard contains image characteristics,
noise residuals, frequency information,
patch energy and model sensitivity analysis.

Highlighted regions are not confirmed
AI-generated or manipulated pixels.

## Downloading Results

Click Download Analysis Report to save
the JSON analysis report.

Click Download Dashboard to save the
forensic visualization as a PNG image.

## Analyzing Another Image

Click Remove and select another image.

## Closing the Application

Close the browser when finished.

Press CTRL+C in the server terminal
to stop the application.