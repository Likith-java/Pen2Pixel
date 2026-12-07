"""Safe checkpoint loading without importing any training code."""

from __future__ import annotations

import hashlib
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

import torch

from inference.errors import CheckpointError, VocabularyMismatchError
from models.crnn_ctc_model import CRNNCTC
from models.vocab import CTCVocabulary

REQUIRED_KEYS = {"model_state_dict", "vocab", "config", "model_config", "metadata"}
SUPPORTED_ARCHITECTURES = {"crnn_ctc"}


@dataclass(frozen=True)
class LoadedCheckpoint:
    model: CRNNCTC
    vocabulary: CTCVocabulary
    config: dict[str, Any]
    metadata: dict[str, Any]
    model_id: str
    load_seconds: float


def _file_digest(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()[:12]


def load_checkpoint(
    checkpoint_path: str | Path,
    expected_config: Mapping[str, Any] | None = None,
    device: str = "cpu",
) -> LoadedCheckpoint:
    """Load and validate a CTC checkpoint using ``weights_only=True``."""
    if device not in {"cpu", "auto"}:
        raise CheckpointError(f"unsupported inference device: {device!r}")
    path = Path(checkpoint_path)
    if not path.is_file():
        raise CheckpointError(f"checkpoint not found: {path}")

    started = time.perf_counter()
    try:
        payload = torch.load(path, map_location="cpu", weights_only=True)
    except Exception as exc:
        raise CheckpointError(f"could not load checkpoint: {exc}") from exc
    if not isinstance(payload, dict) or not REQUIRED_KEYS.issubset(payload):
        raise CheckpointError("checkpoint is missing required fields")

    architecture = str(payload["model_config"].get("architecture", ""))
    if architecture not in SUPPORTED_ARCHITECTURES:
        raise CheckpointError(f"unsupported checkpoint architecture: {architecture!r}")

    try:
        vocabulary = CTCVocabulary.from_dict(payload["vocab"])
    except Exception as exc:
        raise CheckpointError(f"invalid checkpoint vocabulary: {exc}") from exc
    if expected_config is not None:
        expected = CTCVocabulary.from_config(expected_config)
        if expected.chars != vocabulary.chars or expected.blank_index != vocabulary.blank_index:
            raise VocabularyMismatchError("checkpoint vocabulary does not match configured vocabulary")

    checkpoint_config = payload["config"]
    model_cfg = checkpoint_config["model"]
    try:
        model = CRNNCTC(
            vocab_size=len(vocabulary.chars),
            cnn_channels=model_cfg["cnn_channels"],
            hidden_size=int(model_cfg["lstm_hidden_size"]),
            dropout=float(model_cfg["dropout"]),
        )
        model.load_state_dict(payload["model_state_dict"], strict=True)
    except Exception as exc:
        raise CheckpointError(f"model configuration/state mismatch: {exc}") from exc

    expected_params = payload["model_config"].get("parameter_count")
    actual_params = sum(int(parameter.numel()) for parameter in model.parameters())
    if expected_params is not None and int(expected_params) != actual_params:
        raise CheckpointError(
            f"parameter count mismatch: checkpoint={expected_params}, model={actual_params}"
        )

    model.to(torch.device("cpu")).eval()
    return LoadedCheckpoint(
        model=model,
        vocabulary=vocabulary,
        config=dict(checkpoint_config),
        metadata=dict(payload["metadata"]),
        model_id=_file_digest(path),
        load_seconds=time.perf_counter() - started,
    )
