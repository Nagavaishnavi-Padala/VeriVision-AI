# Detection Sensitivity Recovery

## Module 21 Part 2

### Objective

Recover AI-generated image detection sensitivity
while reducing false positives on authentic and
WhatsApp-compressed photographs.

### Experimental Configuration

Three authentic-only training references were evaluated:

- Original COCO: 3500 images.
- Expanded original: 4300 images.
- Expanded augmented: 12400 images.

Four detector configurations were evaluated:

- Semantic-only.
- Forensic-only.
- Semantic-dominant early fusion.
- Semantic-dominant late fusion.

Two authentic-only calibration policies were evaluated,
producing 24 operating configurations.

### Module 17 Reproduction

The historical semantic-only detector was successfully
reconstructed.

- Accuracy: 84.375%.
- ROC-AUC: 89.71%.
- Recall: 71.43%.
- False positive rate: 12%.

### Selected Experimental Candidate

Expanded original late fusion using 4300 authentic
training images and original validation calibration.

- Semantic anomaly score weight: 90%.
- Forensic anomaly score weight: 10%.
- Calibration images: 500.

### Diagnostic Results

- Accuracy: 90.625%.
- Balanced accuracy: 83.71%.
- ROC-AUC: 85.14%.
- Authentic images correctly classified: 24/25.
- WhatsApp images correctly classified: 9/9.
- AI-generated images correctly classified: 5/7.
- False positive rate: 4%.

### Benchmark Results

| Dataset | Accuracy | Recall | FPR |
|---|---:|---:|---:|
| COCO and Synthbuster | 69.10% | 44.80% | 6.60% |
| Controlled JPEG | 68.50% | 44.00% | 7.00% |
| Tiny-GenImage | 54.00% | 54.57% | 46.57% |

### Findings

Increasing training diversity helped diagnostic
performance. Extensive augmentation reduced detection
sensitivity on the diagnostic dataset, although some
augmented candidates performed better on Synthbuster.

Semantic-dominant late fusion provided promising
diagnostic performance while retaining both feature groups.

### Limitations

The diagnostic dataset contains only 32 images.
Previously evaluated datasets were used for development
comparison and candidate selection.

The high external false positive rate indicates
remaining domain generalization limitations.

Independent real-world validation is required.

The selected candidate is not yet approved for deployment.
Existing model artifacts remain unchanged.

### Dashboard

![Recovery Dashboard](../results/figures/recovery_v2/recovery_dashboard.png)