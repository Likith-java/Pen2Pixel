"""Independent MNIST loading and tensor transformation pipeline."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping

import numpy as np
import torch

from config import get_path
from dataset.idx import load_mnist_images, validate_idx_split

MNIST_SPLIT_FILES = {
    "train": ("train-images.idx3-ubyte", "train-labels.idx1-ubyte"),
    "test": ("t10k-images.idx3-ubyte", "t10k-labels.idx1-ubyte"),
}


@dataclass(frozen=True)
class MnistSplit:
    """A memory-mapped MNIST split with labels preserved."""

    images: np.ndarray
    labels: np.ndarray
    integrity_ok: bool
    issues: tuple[str, ...]


def load_mnist_split(config: Mapping[str, object], split: str) -> MnistSplit:
    """Load a validated MNIST split without copying image data."""
    if split not in MNIST_SPLIT_FILES:
        raise ValueError(f"unknown MNIST split: {split!r}")
    mnist_dir = get_path(config, "paths.mnist_dir")
    image_name, label_name = MNIST_SPLIT_FILES[split]
    mnist_cfg = config["dataset"]["mnist"]
    report = validate_idx_split(
        mnist_dir / image_name,
        mnist_dir / label_name,
        int(mnist_cfg["expected_rows"]),
        int(mnist_cfg["expected_cols"]),
        int(mnist_cfg["expected_label_classes"]),
        split,
    )
    images = load_mnist_images(mnist_dir / image_name, report)
    labels = np.memmap(
        mnist_dir / label_name,
        dtype=np.uint8,
        mode="r",
        offset=8,
        shape=(report.label_count,),
    )
    return MnistSplit(images, labels, report.ok, report.issues)


def mnist_to_tensor(images: np.ndarray, config: Mapping[str, object]) -> torch.Tensor:
    """Normalize raw MNIST bytes into ``(N, 1, 28, 28)`` float tensors."""
    low, high = (float(value) for value in config["preprocessing"]["normalization_range"])
    array = np.asarray(images, dtype=np.float32) / 255.0
    tensor = torch.from_numpy((array * (high - low) + low).copy())
    if tensor.dim() == 3:
        tensor = tensor.unsqueeze(1)
    return tensor.float()
