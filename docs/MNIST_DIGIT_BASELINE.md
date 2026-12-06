# MNIST Digit CNN — Supporting Baseline

**Scope:** This is a **supporting character-recognition experiment only**. It classifies isolated 28×28 grayscale digits into 10 classes. **It does not demonstrate English handwritten text-line recognition**, which remains the project's primary task and requires IAM data and the CRNN-CTC model.

## Architectural decisions

| Decision | Justification |
|---|---|
| Two convolutional blocks (1→32→64 channels, 3×3 kernels, ReLU) | Sufficient capacity for 28×28 digit strokes while keeping CPU training cheap. Padding preserves spatial size before pooling. |
| Max-pooling twice (28→14→7) | Provides local translation tolerance and reduces parameters before the classifier. |
| Single hidden fully connected layer (128 units) with dropout 0.25 | Keeps the classification head small and reduces overfitting on a simple dataset. |
| Raw logits output with `CrossEntropyLoss` | Numerically stable standard for multi-class classification; no explicit softmax needed in training. |
| Adam optimizer, lr 0.001 | Reliable default for a compact CNN; configurable in `configs/default.yaml`. |
| CPU-first device selection | CUDA is used only if configured and actually available; this run used `cpu`. |
| Seeded train/validation split (5,000 from train) | Deterministic and keeps the official test split untouched until final evaluation. |
| Best-validation checkpoint | Avoids selecting a model on test data. |

## Training configuration

- Epochs: 3
- Batch size: 64
- Learning rate: 0.001
- Validation size: 5,000 (from MNIST train)
- Training samples: 55,000
- Seed: from `random.seed` in config
- Device: CPU

## Results (actual, from the untouched test split)

- Accuracy: **0.9884**
- Macro precision / recall / F1: **0.9884 / 0.9884 / 0.9884**
- Misclassified: 116 / 10,000
- Full class-wise performance and confusion matrix: `reports/digit_evaluation.md`
- Misclassified examples: `reports/figures/mnist_digit_errors.png`
- Error analysis: `reports/digit_error_analysis.md`

These figures come from real predictions by the saved checkpoint; no result is estimated or fabricated.

## Reproducing

```powershell
cd handwriting-recognition
..\.venv\Scripts\python.exe -m training.mnist_digit
..\.venv\Scripts\python.exe -m evaluation.evaluate_digit
```

Checkpoint: `handwriting-recognition/models/saved/digit_cnn.pt` (gitignored). It contains model state, model configuration, class mapping, training metadata and framework versions.
