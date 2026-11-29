# Image Degradation and Robustness Evaluation

## Overview

This experiment evaluates how real-world image transformations affect the reliability of Universal Attribution when identifying synthetic image sources.

We applied 10 degradation conditions to 27,000 held-out GenImage test images, producing 270,000 transformed images.

## Dataset

- Dataset: GenImage
- Original test images: 27,000
- Image sources: 9 (8 synthetic generators and Real)
- Evaluation splits: 5
- Known test images per split: 15,000
- Unknown test images per split: 12,000

The same original test images were used across all five splits to allow consistent comparisons.

## Image Transformations

| Transformation | Conditions |
|---|---|
| JPEG compression | Quality 90, 70, 50 |
| Resizing | 75%, 50%, 25% |
| Sharpening | Factor 1.5, 2.5 |
| Screenshot simulation | Mobile screenshot |
| Combined degradation | Resize 50% + JPEG 70 + JPEG 70 |

Each transformation starts from the original image. Outputs are stored as PNG files to preserve the transformed pixels without introducing additional compression during saving.

The mobile screenshot condition uses a simulated screenshot template rather than an actual phone screenshot.

## Model Evaluation

We evaluated the transformed images using the existing Universal Attribution pipeline:

- Backbone: OpenCLIP ViT-B/16 (LAION-2B)
- Classifier: Previously trained Logistic Regression
- Selected CLIP blocks: 8, 7, 6, 3, 3 across five splits
- Preprocessing: Same configuration as the original baseline
- No additional model training

Evaluation metrics:

- Known-source accuracy
- Unknown-generator AUC
- Open Set Classification Rate (OSCR)

A separate clean-image control evaluation reproduced the original baseline results.

## Results

Average performance across five splits:

| Condition | Accuracy | AUC | OSCR |
|---|---:|---:|---:|
| Clean baseline | 94.29% | 76.61% | 75.02% |
| JPEG 90 | 74.99% | 59.31% | 50.83% |
| JPEG 70 | 51.67% | 53.27% | 34.36% |
| JPEG 50 | 42.41% | 45.25% | 24.09% |
| Resize 75% | 92.66% | 72.15% | 69.72% |
| Resize 50% | 70.25% | 53.74% | 40.28% |
| Resize 25% | 41.00% | 47.01% | 20.20% |
| Sharpen 1.5 | 95.40% | 77.68% | 76.47% |
| Sharpen 2.5 | 93.70% | 75.09% | 73.40% |
| Mobile screenshot | 20.65% | 46.49% | 10.63% |
| Combined degradation | 42.37% | 49.30% | 27.08% |

## Key Findings

- Mobile screenshot simulation caused the largest performance reduction.
- Strong JPEG compression and aggressive resizing significantly reduced attribution accuracy.
- Combined resizing and repeated JPEG compression also substantially reduced performance.
- Mild sharpening at factor 1.5 slightly improved the evaluation metrics.
- Unknown-generator detection became less reliable under several transformations.

These findings suggest that image source attribution can be sensitive to common image modifications.

## Repository Files

- `generate_degraded_test_images.py` — Generates the 10 degradation conditions.
- `evaluate_degraded_images.py` — Evaluates transformed images with the existing attribution models.
- `evaluate_clean_control.py` — Verifies the original clean baseline.
- `requirements.txt` — Image-generation dependencies.

## Results and Reproducibility

The final results are stored in `results/image_degradation/`:

- `metrics_mean_by_condition.csv` — Average metrics across five splits.
- `metrics_all_splits.csv` — Individual split results.
- `clean_metrics.csv` — Verified clean-control results.

The experiment was executed on the University at Albany DGX cluster. Reproduction requires the original GenImage test images, pretrained backbone, and saved Logistic Regression classifiers.

Generated images, model artifacts, and cluster execution logs are stored separately and are not included in this repository.
