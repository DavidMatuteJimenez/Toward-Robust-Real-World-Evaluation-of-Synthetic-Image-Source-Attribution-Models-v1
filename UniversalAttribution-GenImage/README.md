# Universal Attribution — GenImage Baseline

## Overview

This folder contains our implementation and evaluation code for **Universal Attribution** on the GenImage dataset. The goal is to identify the source of images from generators seen during training while also evaluating whether the model can distinguish those sources from unfamiliar generators.

We extract features from **OpenCLIP ViT-B/16** and train **Logistic Regression** classifiers on those features. Results from this clean-image baseline are used as the reference for the image degradation experiment.

## Dataset and Evaluation

- **Dataset:** GenImage (eight synthetic generators and real images)
- **Evaluation splits:** Five, with different known and unknown sources in each split
- **Known-source test set:** 15,000 images per split (five known classes)
- **Unknown-source test set:** 12,000 images per split (four held-out classes)
- **Backbone:** OpenCLIP ViT-B/16, with 12 transformer blocks

Known sources are classified into one of the five trained classes. Unknown-generator evaluation measures how well the model separates known-source images from images produced by held-out generators.

## Methodology

1. Extract CLIP features from the intermediate transformer blocks.
2. Train a separate Logistic Regression classifier for each evaluated block.
3. Search for a suitable regularization value, **C**, using 45 candidates from 10^-6 to 10^5 for each block.
4. Select a block and its C value using validation AUC, then report held-out evaluation results.
5. Save selected classifiers and predictions for later image degradation testing.

The selected blocks for splits 1–5 were **8, 7, 6, 3, and 3**.

## Main Files

| File or folder | Purpose |
|---|---|
| `linear.py` | Original linear-probing experiment script |
| `linear_per_block_C.py` | Per-block search for Logistic Regression regularization values |
| `analyze_run3_validation.py` | Summarizes validation-based block selection and existing evaluation results |
| `linear_generator_robustness.py` | Evaluates held-out test images and saves classifiers and predictions for robustness analysis |
| `configs/` | Backbone settings and dataset split definitions |
| `models/` | Logistic Regression and KNN model support |
| `utils/` | Data loading, preprocessing, feature extraction, and evaluation helpers |
| `requirements.txt` | Main model dependencies |

## Clean Baseline Results

| Split | Selected block | Known accuracy | Unknown AUC | OSCR |
|---|---:|---:|---:|---:|
| 1 | 8 | 86.83% | 67.21% | 63.48% |
| 2 | 7 | 94.17% | 80.33% | 78.52% |
| 3 | 6 | 94.07% | 73.56% | 71.92% |
| 4 | 3 | 98.11% | 79.70% | 79.30% |
| 5 | 3 | 98.29% | 82.26% | 81.88% |
| **Mean** | — | **94.29%** | **76.61%** | **75.02%** |

- **Known accuracy:** Correct classification among known source classes.
- **Unknown AUC:** Ability to separate known from unknown sources using prediction confidence.
- **OSCR:** Open-set metric combining known-source classification and unknown-source rejection.

## Results and Reproducibility

Detailed CSV files are stored in [`../results/clean_baseline/`](../results/clean_baseline/) and [`../results/unknown_generator_analysis/`](../results/unknown_generator_analysis/). The [`../results/README.md`](../results/README.md) explains their contents.

Running the training and evaluation scripts requires the GenImage data, pretrained backbone, appropriate GPU environment, and local path configuration. `analyze_run3_validation.py` also expects experiment output files and logs that are not included in this repository. Saved classifier artifacts are kept separately and are not uploaded to GitHub.
