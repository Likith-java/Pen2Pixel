"""Classification metrics computed directly with NumPy (no extra dependency)."""

from __future__ import annotations

from typing import Any

import numpy as np


def classification_metrics(y_true: np.ndarray, y_pred: np.ndarray, num_classes: int) -> dict[str, Any]:
    """Compute accuracy, per-class precision/recall/F1 and a confusion matrix."""
    truth = np.asarray(y_true, dtype=np.int64)
    predicted = np.asarray(y_pred, dtype=np.int64)
    if truth.shape != predicted.shape:
        raise ValueError("y_true and y_pred must have the same shape")
    if num_classes <= 0:
        raise ValueError("num_classes must be positive")

    matrix = np.zeros((num_classes, num_classes), dtype=np.int64)
    for actual, guess in zip(truth, predicted):
        if 0 <= actual < num_classes and 0 <= guess < num_classes:
            matrix[actual, guess] += 1

    total = int(truth.size)
    accuracy = float(np.trace(matrix) / total) if total else 0.0
    per_class: list[dict[str, Any]] = []
    for index in range(num_classes):
        tp = int(matrix[index, index])
        fp = int(matrix[:, index].sum()) - tp
        fn = int(matrix[index, :].sum()) - tp
        support = tp + fn
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / support if support else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        per_class.append(
            {
                "class": index,
                "precision": precision,
                "recall": recall,
                "f1": f1,
                "support": support,
            }
        )

    return {
        "accuracy": accuracy,
        "macro_precision": float(np.mean([row["precision"] for row in per_class])),
        "macro_recall": float(np.mean([row["recall"] for row in per_class])),
        "macro_f1": float(np.mean([row["f1"] for row in per_class])),
        "per_class": per_class,
        "confusion_matrix": matrix.tolist(),
        "total": total,
    }
