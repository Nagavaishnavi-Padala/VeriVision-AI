# Alternative Anomaly Detection

## Module 21 Part 4

Four anomaly detection algorithms were compared:

- Isolation Forest
- One-Class SVM
- K-Nearest Neighbors
- Regularized Mahalanobis Distance

Each algorithm was evaluated using semantic,
forensic and fused features.

## Training and Calibration

- Authentic original training images: 4300
- Authentic original calibration images: 700
- COCO/Synthbuster benchmark images: 2000
- Alternative models: 12
- Synthetic training images: 0

## Development Benchmark

KNN semantic achieved:

- Balanced accuracy: 60.60%
- AI recall: 22.70%
- False positive rate: 1.50%
- ROC-AUC: 90.47%

None of the alternative models met both proposed
performance targets on this benchmark.

## Final Pilot Comparison

- Pilot images: 28
- Authentic pairs: 10
- ChatGPT-generated pairs: 4
- Total models compared: 15
- Highest mean pilot balanced accuracy model:
  mahalanobis__semantic

## Limitations

The previously evaluated pilot dataset was reused
for development comparison. It does not constitute
fresh independent validation of the alternative models.

No model retraining or threshold adjustment was
performed using the pilot images.

External generalization of the alternative models
has not been established.

The small pilot sample does not support reliable
cross-generator performance claims.

## Conclusion

VeriVision AI remains an experimental academic
image authentication prototype.

No evaluated candidate is approved for reliable
real-world deployment.

All previously trained models and frozen artifacts
were preserved.
