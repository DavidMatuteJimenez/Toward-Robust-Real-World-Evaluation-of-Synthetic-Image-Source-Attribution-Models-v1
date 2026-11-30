# Toward Robust, Real-World Evaluation of Synthetic Image Source Attribution Models (v1)

## Overview

This University at Albany research project investigates how reliably **Universal Attribution** can identify the source of an image. We evaluate performance on known image sources, test whether the model can recognize images from unfamiliar generators, and measure how real-world image changes affect its predictions.

The experiments use the **GenImage** dataset and an **OpenCLIP ViT-B/16** backbone with Logistic Regression classifiers.

## Research Experiments

| Experiment | Purpose | Folder |
|---|---|---|
| Clean baseline | Evaluate known-source classification and unknown-generator detection across five splits | [`UniversalAttribution-GenImage/`](UniversalAttribution-GenImage/) |
| Image degradation | Evaluate the existing classifiers after JPEG compression, resizing, sharpening, screenshot simulation, and combined changes | [`image_degradation/`](image_degradation/) |

The degradation experiment uses the same held-out test images and trained classifiers as the clean evaluation; the classifiers are **not retrained** on degraded images.

## Dataset and Evaluation

- **Dataset:** GenImage, with eight synthetic generators and real images
- **Evaluation:** Five splits with different known and unknown image sources
- **Held-out images:** 27,000 unique test images (15,000 known and 12,000 unknown per split)
- **Main metrics:** Known-source accuracy, unknown-generator AUC, and Open Set Classification Rate (OSCR)

For the image degradation experiment, 10 transformations were applied to the 27,000 images, producing 270,000 transformed images.

## Key Results

Average results across the five splits:

| Evaluation | Known accuracy | Unknown AUC | OSCR |
|---|---:|---:|---:|
| Clean baseline | 94.29% | 76.61% | 75.02% |
| Mobile screenshot simulation | 20.65% | 46.49% | 10.63% |
| JPEG quality 50 | 42.41% | 45.25% | 24.09% |
| Resize to 25% | 41.00% | 47.01% | 20.20% |
| Sharpening factor 1.5 | 95.40% | 77.68% | 76.47% |

**Main finding:** Attribution performance drops substantially after some common image changes, especially the simulated mobile screenshot transformation, strong JPEG compression, and aggressive resizing. Mild sharpening showed a small improvement in this evaluation.

See [`image_degradation/README.md`](image_degradation/README.md) for all 10 conditions and their results.

## Repository Structure

| Location | Contents |
|---|---|
| [`UniversalAttribution-GenImage/`](UniversalAttribution-GenImage/) | Baseline model code, configuration, and evaluation utilities |
| [`image_degradation/`](image_degradation/) | Degradation generation and evaluation scripts |
| [`results/`](results/) | Baseline metrics, unknown-generator analysis, and degradation results |

Each folder has additional documentation explaining its files and findings.

## Reproducibility

The experiments were run on the University at Albany DGX cluster. The repository provides the source code, configuration files, dependencies, and selected results. The GenImage dataset, pretrained model assets, saved classifiers, generated images, and cluster logs are not included. Reproduction requires those external resources and appropriate local path configuration.

## Research Attribution

This project builds on the **Universal Attribution** research approach and the **GenImage** dataset. Original research credits and applicable licensing terms should be retained when reusing the underlying implementation.
