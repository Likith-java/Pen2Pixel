"""CTC batching and explicit alignment validation."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping

import torch

from models.vocab import CTCVocabulary
from preprocessing.augment import augment_training_image
from preprocessing.preprocess import preprocess_image


class InfeasibleAlignmentError(ValueError):
    """Raised when CTC cannot align a target to its downsampled input."""


@dataclass(frozen=True)
class CTCBatch:
    images: torch.Tensor
    input_lengths: torch.Tensor
    targets: torch.Tensor
    target_lengths: torch.Tensor
    transcriptions: tuple[str, ...]
    line_ids: tuple[str, ...]
    unknown_counts: tuple[int, ...]


def cnn_output_length(image_width: int) -> int:
    """Width after two ceil-mode 2x max-pooling layers."""
    return (((int(image_width) + 1) // 2) + 1) // 2


def collate_ctc(
    items: list[dict[str, Any]],
    config: Mapping[str, Any],
    vocabulary: CTCVocabulary,
    augment: bool = False,
) -> CTCBatch:
    """Preprocess, pad and encode a batch of IAM line samples."""
    if not items:
        raise ValueError("cannot collate an empty CTC batch")

    samples: list[Any] = []
    for index, item in enumerate(items):
        image_array = item["image"].numpy()
        if augment:
            image_array = augment_training_image(image_array, config, index)
        samples.append(preprocess_image(image_array, config))
    height = samples[0].height
    pad_value = samples[0].pad_value
    max_width = max(sample.input_length for sample in samples)
    images = torch.full((len(samples), 1, height, max_width), pad_value, dtype=torch.float32)
    input_lengths = torch.tensor([sample.input_length for sample in samples], dtype=torch.long)
    for index, sample in enumerate(samples):
        if sample.height != height:
            raise ValueError("all CTC batch images must share the configured height")
        images[index, :, :, : sample.input_length] = sample.tensor

    encoded: list[int] = []
    target_lengths: list[int] = []
    unknown_counts: list[int] = []
    empty: list[str] = []
    for item in items:
        text = str(item["transcription"])
        if not text.strip():
            empty.append(str(item["line_id"]))
        indices, unknown_count = vocabulary.encode(text)
        encoded.extend(indices)
        target_lengths.append(len(indices))
        unknown_counts.append(unknown_count)
    if empty:
        raise ValueError("empty transcriptions: " + ", ".join(empty))

    targets = torch.tensor(encoded, dtype=torch.long)
    target_lengths_tensor = torch.tensor(target_lengths, dtype=torch.long)
    batch = CTCBatch(
        images=images,
        input_lengths=input_lengths,
        targets=targets,
        target_lengths=target_lengths_tensor,
        transcriptions=tuple(str(item["transcription"]) for item in items),
        line_ids=tuple(str(item["line_id"]) for item in items),
        unknown_counts=tuple(unknown_counts),
    )
    validate_ctc_batch(batch, vocabulary)
    return batch


def validate_ctc_batch(batch: CTCBatch, vocabulary: CTCVocabulary) -> None:
    """Validate shapes, lengths, indices and CTC alignment feasibility."""
    if batch.images.dim() != 4 or batch.images.shape[1] != 1:
        raise ValueError(f"expected images (B,1,H,W), got {tuple(batch.images.shape)}")
    if batch.input_lengths.numel() != batch.images.size(0):
        raise ValueError("input_lengths must contain one value per image")
    if batch.target_lengths.numel() != batch.images.size(0):
        raise ValueError("target_lengths must contain one value per image")
    if int(batch.targets.numel()) != int(batch.target_lengths.sum()):
        raise ValueError("flattened targets do not match target_lengths")
    if torch.any(batch.input_lengths <= 0) or torch.any(batch.input_lengths > batch.images.size(3)):
        raise ValueError("input lengths must be in 1..image_width")
    if torch.any(batch.target_lengths <= 0):
        raise ValueError("target lengths must be positive")

    blank = vocabulary.blank_index
    if torch.any(batch.targets == blank):
        raise ValueError("targets contain the CTC blank index")
    if torch.any(batch.targets < 0) or torch.any(batch.targets >= len(vocabulary.chars)):
        raise ValueError("target index outside vocabulary")

    infeasible: list[str] = []
    for index, (image_width, target_length) in enumerate(
        zip(batch.input_lengths.tolist(), batch.target_lengths.tolist())
    ):
        if cnn_output_length(int(image_width)) < int(target_length):
            infeasible.append(
                f"{batch.line_ids[index]}: image_width={image_width} "
                f"ctc_time={cnn_output_length(int(image_width))} target_length={target_length}"
            )
    if infeasible:
        raise InfeasibleAlignmentError(
            "CTC target longer than downsampled input: " + "; ".join(infeasible)
        )
