# Toward Robust, Real-World Evaluation of Synthetic Image Source Attribution Models (v1)

This research project investigates synthetic image source attribution using Universal Attribution and the GenImage dataset, focusing on model performance across known and unknown image generators and robustness under real-world image transformations.

## Implementation

### UniversalAttribution-GenImage

Reproduction of Universal Attribution using CLIP ViT-B/16 features and linear probing.

Includes:
- Original linear-probing implementation
- Independent C optimization across transformer blocks
- Validation-based model selection
- Generator Robustness clean-baseline evaluation across five GenImage splits
- Known and unknown generator performance, confidence, and image-resolution analysis

## Clean Baseline Results

Average performance across five splits:

- **Known-generator accuracy:** 94.29%
- **Unknown-generator AUC:** 76.61%
- **OSCR:** 75.02%

Detailed experimental results are available in the `results/` directory.

## Future Research

- JPEG compression
- Image resizing
- Blurring and sharpening
- Screenshot-related transformations
- Robustness evaluation across known and unknown image generators

## Attribution

Based on the Universal Attribution research implementation. Original author credits and applicable licensing terms should be preserved.
