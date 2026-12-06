# Pen2Pixel — Exploratory Data Analysis

Figures and statistics below are computed from local, validated datasets only.
No IAM data was downloaded or fabricated.

## MNIST

- Train images: 60000; test images: 10000
- Dimensions: (28, 28) (all samples)
- Pixel range: 0..255; mean=33.318
- Integrity: train=True, test=True
- Class distribution (train): 0:5923, 1:6742, 2:5958, 3:6131, 4:5842, 5:5421, 6:5918, 7:6265, 8:5851, 9:5949
- Lowest per-image std: 31.850; highest: 119.160
- No invalid samples were detected by the Milestone 3 integrity checks; low-contrast samples are shown as potentially ambiguous, not labelled invalid.

Figures:

- `reports/figures/mnist_class_distribution.png`
- `reports/figures/mnist_pixel_intensity.png`
- `reports/figures/mnist_dimensions.png`
- `reports/figures/mnist_sample_grid.png`
- `reports/figures/mnist_low_contrast_samples.png`

## IAM

- IAM is BLOCKED: missing lines.txt, forms.txt, writers.txt, split/train.txt, split/val.txt, split/test.txt. No IAM figures or statistics are generated.

Figures:

- none (dataset unavailable)

## Preprocessing Justification

- MNIST: grayscale bytes normalized to the configured range; labels are preserved unchanged.
- IAM: grayscale conversion, explicit foreground polarity normalization, aspect-ratio-preserving height resize and padding for batches; no horizontal stretching.
- Augmentation is training-only, mild, seeded and config-driven; validation/test/inference never call it.
