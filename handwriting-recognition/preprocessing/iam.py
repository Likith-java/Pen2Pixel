"""IAM line-image pipeline adapted from the shared preprocessing logic."""

from __future__ import annotations

from pathlib import Path
from typing import Mapping

import cv2
import numpy as np
import torch

from preprocessing.preprocess import PreprocessedSample, PreprocessingError, collate_preprocessed, preprocess_image


def load_line_image(image: str | Path | bytes | np.ndarray) -> np.ndarray:
    """Load a line image as a single-channel uint8 array."""
    if isinstance(image, np.ndarray):
        if image.ndim == 3:
            return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        if image.ndim == 2:
            return image.copy()
        raise PreprocessingError("line image array must be 2-D or 3-D")
    if isinstance(image, (str, Path)):
        loaded = cv2.imread(str(image), cv2.IMREAD_GRAYSCALE)
        if loaded is None:
            raise PreprocessingError(f"could not read IAM line image: {image}")
        return loaded
    if isinstance(image, bytes):
        buffer = np.frombuffer(image, dtype=np.uint8)
        loaded = cv2.imdecode(buffer, cv2.IMREAD_GRAYSCALE)
        if loaded is None:
            raise PreprocessingError("could not decode IAM line image bytes")
        return loaded
    raise PreprocessingError(f"unsupported IAM image input: {type(image).__name__}")


def normalize_foreground(gray: np.ndarray, policy: str) -> np.ndarray:
    """Make ink polarity consistent (default: bright ink on dark background)."""
    if gray.ndim != 2:
        raise PreprocessingError("foreground normalization expects a grayscale image")
    median = float(np.median(gray))
    if policy == "auto":
        return 255 - gray if median > 127 else gray
    if policy == "ink_high":
        return 255 - gray if median > 127 else gray
    if policy == "ink_low":
        return gray if median > 127 else 255 - gray
    raise PreprocessingError(f"unsupported foreground_policy: {policy}")


def preprocess_iam_line(image: str | Path | bytes | np.ndarray, config: Mapping[str, object]) -> PreprocessedSample:
    """Load, polarity-normalize and preprocess one IAM line image."""
    policy = str(config["preprocessing"]["foreground_policy"])
    gray = normalize_foreground(load_line_image(image), policy)
    return preprocess_image(gray, config)


def preprocess_iam_batch(
    images: list[str | Path | bytes | np.ndarray], config: Mapping[str, object]
) -> tuple[torch.Tensor, torch.Tensor]:
    """Preprocess and pad a list of IAM line images for batching."""
    samples = [preprocess_iam_line(image, config) for image in images]
    return collate_preprocessed(samples)
