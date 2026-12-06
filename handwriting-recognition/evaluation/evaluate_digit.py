"""Evaluate the saved digit CNN on the untouched MNIST test split."""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
from matplotlib import pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from torch.utils.data import DataLoader  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "handwriting-recognition"))

from config import get_path, load_config  # noqa: E402
from evaluation.metrics import classification_metrics  # noqa: E402
from models.digit_cnn import NUM_CLASSES  # noqa: E402
from preprocessing.mnist import load_mnist_split, mnist_to_tensor  # noqa: E402
from training.mnist_digit import (  # noqa: E402
    IndexedMnistDataset,
    build_model_from_checkpoint,
    load_checkpoint,
    select_device,
)


def _error_figure(images: np.ndarray, indices: np.ndarray, truth: np.ndarray, predicted: np.ndarray, path: Path) -> None:
    count = min(16, len(indices))
    fig, axes = plt.subplots(4, 4, figsize=(8, 8))
    fig.suptitle("Misclassified MNIST test samples (actual / predicted)")
    for ax, index in zip(axes.flat, indices[:count]):
        ax.imshow(np.asarray(images[index]), cmap="gray", vmin=0, vmax=255)
        ax.set_title(f"{truth[index]} / {predicted[index]}")
        ax.axis("off")
    for ax in axes.flat[count:]:
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def evaluate(config) -> dict[str, object]:
    checkpoint_path = get_path(config, "paths.model_dir") / str(config["training"]["digit"]["checkpoint_name"])
    payload = load_checkpoint(checkpoint_path)
    model = build_model_from_checkpoint(payload)
    device = select_device(config)
    model.to(device).eval()

    split = load_mnist_split(config, "test")
    if not split.integrity_ok:
        raise ValueError(f"MNIST test split failed integrity checks: {split.issues}")
    indices = np.arange(len(split.images), dtype=np.int64)
    loader = DataLoader(
        IndexedMnistDataset(split.images, split.labels, indices),
        batch_size=int(config["training"]["digit"]["batch_size"]),
        shuffle=False,
        num_workers=0,
    )

    predictions: list[int] = []
    targets: list[int] = []
    with torch.no_grad():
        for images, labels in loader:
            inputs = mnist_to_tensor(images.numpy(), config).to(device)
            outputs = model(inputs)
            predictions.extend(outputs.argmax(dim=1).cpu().tolist())
            targets.extend(labels.tolist())

    predicted_array = np.asarray(predictions, dtype=np.int64)
    target_array = np.asarray(targets, dtype=np.int64)
    metrics = classification_metrics(target_array, predicted_array, NUM_CLASSES)
    misclassified = np.where(predicted_array != target_array)[0]

    report_path = get_path(config, "paths.digit_report")
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_lines = [
        "# MNIST Digit CNN — Test Evaluation",
        "",
        "**Scope:** supporting character-recognition experiment only. "
        "These results do **not** demonstrate English handwritten line recognition.",
        "",
        f"- Checkpoint: `{checkpoint_path.relative_to(REPO_ROOT).as_posix()}`",
        f"- Device: {device}",
        f"- Test samples: {metrics['total']} (official MNIST test split, untouched during training)",
        f"- Accuracy: {metrics['accuracy']:.4f}",
        f"- Macro precision: {metrics['macro_precision']:.4f}",
        f"- Macro recall: {metrics['macro_recall']:.4f}",
        f"- Macro F1: {metrics['macro_f1']:.4f}",
        "",
        "## Class-wise performance",
        "",
        "| Class | Precision | Recall | F1 | Support |",
        "|---:|---:|---:|---:|---:|",
    ]
    for row in metrics["per_class"]:
        report_lines.append(
            f"| {row['class']} | {row['precision']:.4f} | {row['recall']:.4f} | {row['f1']:.4f} | {row['support']} |"
        )
    report_lines.extend(
        [
            "",
            "## Confusion matrix (rows = actual, columns = predicted)",
            "",
            "| | " + " | ".join(str(i) for i in range(NUM_CLASSES)) + " |",
            "|---|" + "---:|" * NUM_CLASSES,
        ]
    )
    for index, row in enumerate(metrics["confusion_matrix"]):
        report_lines.append(f"| {index} | " + " | ".join(str(value) for value in row) + " |")
    report_lines.append("")
    report_path.write_text("\n".join(report_lines), encoding="utf-8")

    figures_dir = get_path(config, "paths.figures_dir")
    figures_dir.mkdir(parents=True, exist_ok=True)
    figure_path = figures_dir / "mnist_digit_errors.png"
    _error_figure(split.images, misclassified, target_array, predicted_array, figure_path)

    error_report = get_path(config, "paths.digit_error_report")
    correct_indices = np.where(predicted_array == target_array)[0]
    mis_std = float(np.asarray(split.images[misclassified]).std(axis=(1, 2)).mean()) if len(misclassified) else 0.0
    correct_std = float(np.asarray(split.images[correct_indices]).std(axis=(1, 2)).mean()) if len(correct_indices) else 0.0
    error_lines = [
        "# MNIST Digit CNN — Error Analysis",
        "",
        f"- Misclassified: {len(misclassified)} / {metrics['total']}",
        f"- Mean per-image pixel std (misclassified): {mis_std:.3f}",
        f"- Mean per-image pixel std (correct): {correct_std:.3f}",
        f"- Visual examples: `{figure_path.relative_to(REPO_ROOT).as_posix()}`",
        "",
        "| Test index | Actual | Predicted |",
        "|---:|---:|---:|",
    ]
    for index in misclassified[:20]:
        error_lines.append(f"| {int(index)} | {target_array[index]} | {predicted_array[index]} |")
    error_lines.extend(
        [
            "",
            "Potential causes visible in the grid include ambiguous strokes, unusual glyph shapes "
            "and low-contrast or thin characters. These are observations of actual misclassified "
            "samples, not estimates of line-recognition performance.",
            "",
        ]
    )
    error_report.write_text("\n".join(error_lines), encoding="utf-8")

    return {
        "accuracy": metrics["accuracy"],
        "macro_f1": metrics["macro_f1"],
        "misclassified": int(len(misclassified)),
        "report": report_path.relative_to(REPO_ROOT).as_posix(),
        "error_report": error_report.relative_to(REPO_ROOT).as_posix(),
        "figure": figure_path.relative_to(REPO_ROOT).as_posix(),
    }


if __name__ == "__main__":
    result = evaluate(load_config())
    for key, value in result.items():
        print(f"{key}: {value}")
