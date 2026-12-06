"""Controlled, reproducible augmentation for TRAINING images only.

Augmentation must never be applied to validation, test or inference images.
The transforms are deliberately mild so the transcription remains unchanged.
"""

from __future__ import annotations

from typing import Any, Mapping

import cv2
import numpy as np


class Augmenter:
    """Config-driven augmenter producing deterministic transforms per sample."""

    def __init__(self, config: Mapping[str, Any]) -> None:
        self.settings = config["augmentation"]
        self.enabled = bool(self.settings["enabled"])
        self.seed = int(self.settings["seed"])

    def rng(self, index: int) -> np.random.Generator:
        """Return an independent deterministic generator for one sample."""
        return np.random.default_rng(self.seed + int(index))

    @staticmethod
    def _background_value(image: np.ndarray) -> float:
        return float(np.median(image))

    def _geometric(self, image: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        height, width = image.shape
        background = self._background_value(image)
        result = image
        probabilities = self.settings["probabilities"]

        if rng.random() < float(probabilities["rotation"]):
            angle = float(rng.uniform(-self.settings["rotation_degrees"], self.settings["rotation_degrees"]))
            matrix = cv2.getRotationMatrix2D((width / 2.0, height / 2.0), angle, 1.0)
            result = cv2.warpAffine(
                result, matrix, (width, height), flags=cv2.INTER_LINEAR, borderValue=background
            )

        if rng.random() < float(probabilities["translation"]):
            dx = int(rng.uniform(-1, 1) * self.settings["translate_fraction"] * width)
            dy = int(rng.uniform(-1, 1) * self.settings["translate_fraction"] * height)
            matrix = np.float32([[1, 0, dx], [0, 1, dy]])
            result = cv2.warpAffine(
                result, matrix, (width, height), flags=cv2.INTER_LINEAR, borderValue=background
            )

        if rng.random() < float(probabilities["scale"]):
            factor = float(rng.uniform(*self.settings["scale_range"]))
            scaled = cv2.resize(
                result,
                (max(1, int(round(width * factor))), max(1, int(round(height * factor)))),
                interpolation=cv2.INTER_LINEAR,
            )
            canvas = np.full((height, width), background, dtype=np.uint8)
            target_h, target_w = scaled.shape
            y = max(0, (height - target_h) // 2)
            x = max(0, (width - target_w) // 2)
            copy_h = min(target_h, height - y)
            copy_w = min(target_w, width - x)
            canvas[y : y + copy_h, x : x + copy_w] = scaled[:copy_h, :copy_w]
            result = canvas

        return result

    def _photometric(self, image: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        result = image.astype(np.float32)
        probabilities = self.settings["probabilities"]

        if rng.random() < float(probabilities["brightness"]):
            delta = float(rng.uniform(-self.settings["brightness_delta"], self.settings["brightness_delta"]))
            result += delta

        if rng.random() < float(probabilities["contrast"]):
            factor = float(rng.uniform(*self.settings["contrast_range"]))
            result *= factor

        if rng.random() < float(probabilities["noise"]):
            result += rng.normal(0.0, float(self.settings["noise_std"]), size=result.shape)

        return np.clip(result, 0, 255).astype(np.uint8)

    def augment(self, image: np.ndarray, index: int = 0) -> np.ndarray:
        """Return a possibly augmented copy; dimensions and dtype are preserved."""
        if image.ndim != 2:
            raise ValueError("augmentation expects a single-channel uint8 image")
        if not self.enabled:
            return image.copy()
        rng = self.rng(index)
        return self._photometric(self._geometric(image, rng), rng)


def augment_training_image(image: np.ndarray, config: Mapping[str, Any], index: int = 0) -> np.ndarray:
    """Convenience wrapper; call this only from the training data path."""
    return Augmenter(config).augment(image, index)
