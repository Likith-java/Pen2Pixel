# MNIST Digit CNN — Error Analysis

- Misclassified: 116 / 10000
- Mean per-image pixel std (misclassified): 74.077
- Mean per-image pixel std (correct): 77.473
- Visual examples: `reports/figures/mnist_digit_errors.png`

| Test index | Actual | Predicted |
|---:|---:|---:|
| 115 | 4 | 9 |
| 259 | 6 | 0 |
| 320 | 9 | 8 |
| 321 | 2 | 7 |
| 445 | 6 | 0 |
| 582 | 8 | 2 |
| 583 | 2 | 7 |
| 619 | 1 | 8 |
| 717 | 0 | 5 |
| 740 | 4 | 9 |
| 883 | 3 | 5 |
| 924 | 2 | 7 |
| 947 | 8 | 9 |
| 965 | 6 | 0 |
| 1014 | 6 | 5 |
| 1039 | 7 | 2 |
| 1226 | 7 | 2 |
| 1242 | 4 | 9 |
| 1393 | 5 | 3 |
| 1403 | 1 | 8 |

Potential causes visible in the grid include ambiguous strokes, unusual glyph shapes and low-contrast or thin characters. These are observations of actual misclassified samples, not estimates of line-recognition performance.
