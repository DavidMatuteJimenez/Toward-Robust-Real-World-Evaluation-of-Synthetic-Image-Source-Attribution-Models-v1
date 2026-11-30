# Research Results

## Overview

This folder contains CSV results from our **Universal Attribution** experiments on GenImage. The files cover the clean baseline, predictions for unfamiliar generators, and the image degradation robustness experiment.

All reported accuracy, AUC, and OSCR values are expressed as **percentages**. Unless otherwise noted, the main summary metrics are averages across five evaluation splits.

## Folder Structure

| Folder | Contents |
|---|---|
| [`clean_baseline/`](clean_baseline/) | Clean-image performance across five splits, known-generator accuracy, and confidence analysis |
| [`unknown_generator_analysis/`](unknown_generator_analysis/) | Predicted known classes, confidence scores, and image resolution counts for unfamiliar sources |
| [`image_degradation/`](image_degradation/) | Clean-control metrics and results from 10 image transformation conditions |

## Clean Baseline Files

- `clean_baseline/overall_baseline_metrics.csv` — Accuracy, AUC, OSCR, and selected CLIP block for each split, plus an average row.
- `clean_baseline/known_generator_accuracy.csv` — Accuracy for each known source in each split.
- `clean_baseline/known_confidence_all_splits.csv` — Confidence statistics for correct and incorrect known-source predictions.
- `clean_baseline/block-*_split*_result_details.csv` — Additional source-level results for the selected block in each split.

**Average clean performance:** 94.29% known accuracy, 76.61% unknown AUC, and 75.02% OSCR.

## Unknown-Generator Analysis Files

- `unknown_generator_analysis/unknown_predictions_all_splits.csv` — How often each unfamiliar generator was assigned to each known class.
- `unknown_generator_analysis/unknown_confidence_all_splits.csv` — Confidence statistics for unfamiliar generators.
- `unknown_generator_analysis/resolution_counts.csv` — Image width and height counts by known/unknown category and source.

These files help examine *which* known classes unfamiliar images are confused with and how confident the model is in those predictions.

## Image Degradation Files

- `image_degradation/clean_metrics.csv` — Verified clean-control results for five splits.
- `image_degradation/metrics_all_splits.csv` — Results for each of the 10 degradation conditions across all five splits (50 rows).
- `image_degradation/metrics_mean_by_condition.csv` — Average results for each degradation condition (10 rows).

The clean-control evaluation reproduces the original baseline to two decimal places. For transformation descriptions and a complete results table, see [`../image_degradation/README.md`](../image_degradation/README.md).

## Understanding the Metrics

- **Known accuracy:** Percentage of known-source images assigned to the correct trained class.
- **Unknown AUC:** How well model confidence distinguishes known-source images from images produced by unseen generators; higher is better.
- **OSCR:** Measures known-source classification together with rejection of unknown-source images; higher is better.

Each evaluation split uses **15,000 known-source images and 12,000 unknown-source images**, with different known/unknown source assignments across splits.

## Important Notes

- These files are evaluation summaries, not the original images or complete prediction arrays.
- The image degradation comparison uses the same preprocessing as the verified clean baseline and does **not** retrain the classifiers.
- The full dataset, pretrained models, saved classifier artifacts, and generated images are not included in GitHub.
