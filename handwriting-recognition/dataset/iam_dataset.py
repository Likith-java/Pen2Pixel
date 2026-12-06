"""IAM line-image dataset built from official annotations and partitions."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

from config import get_path
from dataset.iam import read_annotations, read_official_splits, verify_split_integrity


@dataclass(frozen=True)
class IamLineSample:
    line_id: str
    image_path: Path
    transcription: str
    writer_id: str
    status: str


def load_iam_samples(
    config: Mapping[str, Any],
    split_name: str,
    max_samples: int | None = None,
) -> tuple[list[IamLineSample], list[str]]:
    """Load one official IAM split; never invent or merge splits."""
    if split_name not in {"train", "val", "test"}:
        raise ValueError(f"unknown IAM split: {split_name!r}")
    root = get_path(config, "paths.iam_dir")
    iam_cfg = config["dataset"]["iam"]
    annotations = read_annotations(root, iam_cfg["annotations"])
    splits = read_official_splits(root, iam_cfg["split"])
    split_issues, _ = verify_split_integrity(splits, annotations)
    fatal = [issue for issue in split_issues if "overlap" in issue or "multiple splits" in issue]
    if fatal:
        raise ValueError("IAM split integrity failed: " + "; ".join(fatal))

    samples: list[IamLineSample] = []
    issues: list[str] = list(split_issues)
    for line_id in sorted(splits[split_name]):
        line = annotations.lines.get(line_id)
        if line is None:
            issues.append(f"{split_name}/{line_id}: missing annotation")
            continue
        form_folder = line_id.split("-")[0]
        image_path = root / iam_cfg["lines_subdir"] / form_folder / f"{line_id}.png"
        if not image_path.is_file():
            issues.append(f"{split_name}/{line_id}: missing image {image_path}")
            continue
        if line.status.strip().lower() != "ok":
            issues.append(f"{split_name}/{line_id}: status {line.status}")
            continue
        samples.append(IamLineSample(line_id, image_path, line.transcription, line.writer_id, line.status))

    if max_samples is not None:
        samples = samples[:max(0, int(max_samples))]
    return samples, issues


class IamLineDataset(Dataset):
    """In-memory index over IAM line samples; images are decoded on demand."""

    def __init__(self, samples: list[IamLineSample]) -> None:
        self.samples = list(samples)

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> dict[str, Any]:
        sample = self.samples[index]
        image = cv2.imread(str(sample.image_path), cv2.IMREAD_GRAYSCALE)
        if image is None:
            raise ValueError(f"invalid IAM line image: {sample.image_path}")
        return {
            "image": torch.from_numpy(np.array(image, dtype=np.uint8)),
            "transcription": sample.transcription,
            "line_id": sample.line_id,
            "writer_id": sample.writer_id,
        }
