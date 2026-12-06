"""Compact CNN baseline for MNIST digit classification.

This is a supporting character-recognition experiment only. It does not perform
English handwritten text-line recognition.
"""

from __future__ import annotations

import torch
from torch import nn

NUM_CLASSES = 10
INPUT_SHAPE = (1, 28, 28)


class DigitCNN(nn.Module):
    """Two-block CNN with a small fully connected classification head.

    Design decisions:
    - two convolutional blocks are sufficient for 28x28 digits;
    - ReLU adds non-linearity without extra parameters;
    - max-pooling halves spatial size twice (28 -> 14 -> 7);
    - a single hidden layer keeps the CPU training cost low;
    - the final layer returns raw logits for ``CrossEntropyLoss``.
    """

    def __init__(self, num_classes: int = NUM_CLASSES, dropout: float = 0.25) -> None:
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64 * 7 * 7, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(128, num_classes),
        )
        self.num_classes = num_classes

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        """Return logits of shape ``(batch, num_classes)``."""
        if images.dim() != 4 or tuple(images.shape[1:]) != INPUT_SHAPE:
            raise ValueError(f"expected input shape (B, {', '.join(map(str, INPUT_SHAPE))}), got {tuple(images.shape)}")
        return self.classifier(self.features(images))
