# Independent Real-World Validation

## Module 21 Part 3

### Objective

Evaluate frozen anomaly detectors on independent authentic and AI-generated images, including paired WhatsApp-shared copies.

### Dataset

- Total image files: 28
- Distinct source images: 14
- Detectors evaluated: 3
- Model retraining: No
- Threshold adjustment: No

### Independent Results

| Model | Condition | Accuracy | Balanced accuracy | Recall | FPR | ROC-AUC |
|---|---|---:|---:|---:|---:|---:|
| Original Fusion | Original | 42.86% | 30.00% | 0.00% | 40.00% | 20.00% |
| Original Fusion | Whatsapp | 21.43% | 15.00% | 0.00% | 70.00% | 12.50% |
| Late Fusion | Original | 50.00% | 35.00% | 0.00% | 30.00% | 17.50% |
| Late Fusion | Whatsapp | 57.14% | 40.00% | 0.00% | 20.00% | 12.50% |
| Semantic Only | Original | 57.14% | 40.00% | 0.00% | 20.00% | 22.50% |
| Semantic Only | Whatsapp | 64.29% | 45.00% | 0.00% | 10.00% | 22.50% |

### Paired WhatsApp Analysis

| Model | Category | Pairs | Both correct | Correct to incorrect | Incorrect to correct |
|---|---|---:|---:|---:|---:|
| Late Fusion | Authentic | 10 | 7 | 0 | 1 |
| Late Fusion | Synthetic | 4 | 0 | 0 | 0 |
| Semantic Only | Authentic | 10 | 8 | 0 | 1 |
| Semantic Only | Synthetic | 4 | 0 | 0 | 0 |
| Original Fusion | Authentic | 10 | 2 | 4 | 1 |
| Original Fusion | Synthetic | 4 | 0 | 0 | 0 |

### Proposed Performance Targets

- Authentic recognition: at least 90%.
- AI detection recall: at least 70%.
- False positive rate: at most 10%.

All proposed targets met: False.

### Limitations

Original and WhatsApp-shared images are paired observations rather than independent samples.

The dataset is limited in size and diversity. Previous external validation also revealed cross-dataset generalization limitations.

Meeting performance targets does not establish universal reliability or approve deployment.

### Dashboard

![Independent Validation Dashboard](../results/figures/independent_validation_v2/independent_validation_dashboard.png)

## Pilot Evaluation Limitations

The planned minimum of 30 image pairs per class was
reduced due to limited image availability.

The final pilot dataset contained 14 independent source
images and their WhatsApp counterparts, resulting in
28 image files:

- 10 authentic image pairs.
- 4 ChatGPT-generated image pairs.

All three evaluated models achieved 0% synthetic image
recall under both original and WhatsApp conditions.

The expanded semantic-only model reduced the WhatsApp
false positive rate from 70% to 10%.

However, none of the evaluated models demonstrated
sufficient AI-generated image detection reliability.

No model retraining or threshold adjustment was
performed using the pilot dataset.

These findings represent preliminary experimental
results and do not establish cross-generator
generalization or deployment readiness.