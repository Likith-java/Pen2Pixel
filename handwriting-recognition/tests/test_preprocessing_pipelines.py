"""Tests for MNIST/IAM preprocessing, padding and training-only augmentation."""

from __future__ import annotations

import io

import numpy as np
import pytest
import torch
from PIL import Image

from config import load_config
from preprocessing.augment import augment_training_image
from preprocessing.iam import load_line_image, normalize_foreground, preprocess_iam_batch, preprocess_iam_line
from preprocessing.mnist import load_mnist_split, mnist_to_tensor
from preprocessing.preprocess import PreprocessingError


def _iam_png(width: int = 120, height: int = 40) -> bytes:
    array = np.full((height, width), 255, dtype=np.uint8)
    array[10:30, 20:100] = 0
    buffer = io.BytesIO()
    Image.fromarray(array, mode="L").save(buffer, format="PNG")
    return buffer.getvalue()


@pytest.mark.dataset
def test_mnist_pipeline_preserves_labels_and_normalizes() -> None:
    cfg = load_config()
    split = load_mnist_split(cfg, "train")
    assert split.integrity_ok and not split.issues
    images = np.asarray(split.images[:8])
    labels = np.asarray(split.labels[:8])
    tensor = mnist_to_tensor(images, cfg)
    assert tensor.shape == (8, 1, 28, 28)
    assert tensor.dtype == torch.float32
    assert tensor.min() >= 0.0 and tensor.max() <= 1.0
    assert labels.tolist() == [5, 0, 4, 1, 9, 2, 1, 3]
    assert torch.equal(tensor, mnist_to_tensor(images, cfg))


def test_iam_grayscale_polarity_and_aspect_ratio() -> None:
    cfg = load_config()
    gray = load_line_image(_iam_png())
    assert gray.ndim == 2 and gray.shape == (40, 120)
    normalized = normalize_foreground(gray, "auto")
    assert int(normalized[20, 50]) == 255
    assert int(normalized[0, 0]) == 0
    sample = preprocess_iam_line(_iam_png(), cfg)
    expected_width = round(120 * cfg["preprocessing"]["target_height_px"] / 40)
    assert sample.height == cfg["preprocessing"]["target_height_px"]
    assert sample.width == expected_width
    assert sample.tensor.shape == (1, sample.height, sample.width)


def test_iam_batch_padding_and_lengths() -> None:
    cfg = load_config()
    batch, lengths = preprocess_iam_batch([_iam_png(60, 40), _iam_png(120, 40)], cfg)
    assert batch.shape[0] == 2
    assert batch.shape[1] == 1
    assert batch.shape[3] == int(lengths.max())
    assert lengths.tolist()[1] > lengths.tolist()[0]


def test_invalid_image_inputs_are_rejected() -> None:
    cfg = load_config()
    with pytest.raises(PreprocessingError):
        load_line_image(b"not an image")
    with pytest.raises(PreprocessingError):
        preprocess_iam_line(np.zeros((5,), dtype=np.uint8), cfg)


def test_augmentation_is_training_only_and_deterministic() -> None:
    cfg = load_config()
    image = load_line_image(_iam_png())
    assert np.array_equal(augment_training_image(image, cfg, 0), image)

    enabled = load_config(
        overrides={
            "augmentation": {
                "enabled": True,
                "probabilities": {
                    "rotation": 1.0,
                    "translation": 0.0,
                    "scale": 0.0,
                    "brightness": 0.0,
                    "contrast": 0.0,
                    "noise": 0.0,
                },
            }
        }
    )
    first = augment_training_image(image, enabled, 3)
    second = augment_training_image(image, enabled, 3)
    assert first.shape == image.shape and first.dtype == np.uint8
    assert np.array_equal(first, second)

    # Preprocessing itself must not depend on whether augmentation is enabled.
    assert torch.equal(
        preprocess_iam_line(image, cfg).tensor,
        preprocess_iam_line(image, enabled).tensor,
    )
