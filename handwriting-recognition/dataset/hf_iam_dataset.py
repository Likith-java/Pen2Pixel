"""Training adapter for the Teklia IAM-line parquet mirror.

The mirror has no writer IDs, so writer-independent split verification is not
possible. This adapter preserves the declared splits and never mixes them.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pyarrow.parquet as pq
import torch
from torch.utils.data import Dataset

from config.loader import REPO_ROOT

SPLIT_FILES = {"train": "train.parquet", "val": "validation.parquet", "test": "test.parquet"}


class HFLineDataset(Dataset):
    """Lazy line-image dataset backed by one parquet split."""

    def __init__(self, config: dict[str, Any], split: str, max_samples: int | None = None) -> None:
        if split not in SPLIT_FILES:
            raise ValueError(f"unknown HF split: {split!r}")
        root = Path(config["dataset"]["iam_hf_root"])
        if not root.is_absolute():
            root = REPO_ROOT / root
        table = pq.read_table(root / "data" / SPLIT_FILES[split], columns=["image", "text"])
        rows = table.to_pylist()
        if max_samples is not None:
            rows = rows[: max(0, int(max_samples))]
        self.split = split
        self.image_bytes: list[bytes] = [row["image"]["bytes"] for row in rows]
        self.transcriptions: list[str] = [str(row["text"]) for row in rows]

    def __len__(self) -> int:
        return len(self.image_bytes)

    def __getitem__(self, index: int) -> dict[str, Any]:
        image = cv2.imdecode(np.frombuffer(self.image_bytes[index], dtype=np.uint8), cv2.IMREAD_GRAYSCALE)
        if image is None:
            raise ValueError(f"invalid HF IAM image at {self.split}/{index}")
        return {
            "image": torch.from_numpy(np.array(image, dtype=np.uint8)),
            "transcription": self.transcriptions[index],
            "line_id": f"hf-{self.split}-{index:05d}",
            "writer_id": None,
        }
