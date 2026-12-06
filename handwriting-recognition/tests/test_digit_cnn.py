"""Tests for the MNIST digit CNN, checkpointing, CPU inference and metrics."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from config import load_config
from evaluation.metrics import classification_metrics
from models.digit_cnn import DigitCNN
from training.mnist_digit import (
    build_model_from_checkpoint,
    load_checkpoint,
    save_checkpoint,
)


def test_forward_pass_output_shape_and_cpu_inference() -> None:
    model = DigitCNN().eval()
    images = torch.zeros(4, 1, 28, 28, dtype=torch.float32)
    with torch.no_grad():
        logits = model(images)
    assert logits.shape == (4, 10)
    assert torch.isfinite(logits).all()
    assert logits.device.type == "cpu"


def test_invalid_input_shape_is_rejected() -> None:
    model = DigitCNN()
    with pytest.raises(ValueError, match="expected input shape"):
        model(torch.zeros(2, 28, 28))
    with pytest.raises(ValueError, match="expected input shape"):
        model(torch.zeros(2, 1, 32, 32))


def test_checkpoint_save_load_roundtrip(tmp_path) -> None:
    config = load_config()
    model = DigitCNN().eval()
    path = save_checkpoint(
        tmp_path / "digit_cnn.pt",
        model,
        config,
        {"epochs": 1, "best_val_accuracy": 0.5},
    )
    payload = load_checkpoint(path)
    assert set(payload["class_mapping"].keys()) == {str(i) for i in range(10)}
    assert payload["versions"]["torch"].startswith("2.")
    restored = build_model_from_checkpoint(payload).eval()
    with torch.no_grad():
        first = model(torch.zeros(1, 1, 28, 28))
        second = restored(torch.zeros(1, 1, 28, 28))
    assert torch.allclose(first, second)


def test_metrics_are_correct_on_known_example() -> None:
    truth = np.array([0, 1, 2, 2])
    predicted = np.array([0, 1, 2, 0])
    metrics = classification_metrics(truth, predicted, 3)
    assert metrics["accuracy"] == pytest.approx(0.75)
    assert metrics["confusion_matrix"][2][0] == 1
    assert metrics["per_class"][2]["support"] == 2
