"""Reusable, standalone line-recognition inference engine."""

from __future__ import annotations

import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping

import torch

from config import get_path, load_config
from inference.checkpoint import LoadedCheckpoint, load_checkpoint
from inference.errors import InferenceError
from inference.validation import validate_image
from models.decoding import greedy_decode_batch
from preprocessing.preprocess import collate_preprocessed, preprocess_image

_CACHE: dict[str, "LineRecognizer"] = {}


@dataclass(frozen=True)
class RecognitionResult:
    """Structured prediction output with measured timings."""

    text: str
    request_id: str
    model_id: str
    elapsed_ms: float
    preprocessing_ms: float
    inference_ms: float
    model_loading_ms: float
    vocabulary_size: int
    blank_index: int
    warnings: tuple[str, ...] = field(default_factory=tuple)

    def to_dict(self) -> dict[str, Any]:
        return {
            "text": self.text,
            "request_id": self.request_id,
            "model_id": self.model_id,
            "elapsed_ms": round(self.elapsed_ms, 3),
            "preprocessing_ms": round(self.preprocessing_ms, 3),
            "inference_ms": round(self.inference_ms, 3),
            "model_loading_ms": round(self.model_loading_ms, 3),
            "vocabulary_size": self.vocabulary_size,
            "blank_index": self.blank_index,
            "warnings": list(self.warnings),
        }


class LineRecognizer:
    """Loads a checkpoint once and recognizes multiple line images."""

    def __init__(self, config: Mapping[str, Any] | None = None, checkpoint_path: str | Path | None = None) -> None:
        self.requested_config = dict(config or load_config())
        self.checkpoint_path = (
            Path(checkpoint_path)
            if checkpoint_path is not None
            else get_path(self.requested_config, "paths.model_dir")
            / str(self.requested_config["inference"]["checkpoint_name"])
        )
        loaded: LoadedCheckpoint = load_checkpoint(
            self.checkpoint_path,
            expected_config=self.requested_config,
            device=str(self.requested_config["inference"]["device"]),
        )
        self.model = loaded.model
        self.vocabulary = loaded.vocabulary
        self.config = loaded.config
        self.model_id = loaded.model_id
        self.metadata = dict(loaded.metadata)
        self.model_loading_ms = loaded.load_seconds * 1000.0

    def recognize(self, image: Any) -> RecognitionResult:
        """Validate, preprocess, decode and format one line-image prediction."""
        started = time.perf_counter()
        try:
            gray = validate_image(image, self.requested_config)
            sample = preprocess_image(gray, self.config)
            preprocess_end = time.perf_counter()
            batch, lengths = collate_preprocessed([sample])
            with torch.no_grad():
                log_probs, _ = self.model(batch, lengths)
            inference_end = time.perf_counter()
        except InferenceError:
            raise
        except Exception as exc:
            raise InferenceError(f"prediction failed: {exc}") from exc

        text = greedy_decode_batch(log_probs, self.vocabulary.chars, self.vocabulary.blank_index)[0]
        warnings = list(sample.warnings)
        if self.vocabulary.unknown_token in text:
            warnings.append("unknown character token emitted")
        return RecognitionResult(
            text=text,
            request_id=str(uuid.uuid4()),
            model_id=self.model_id,
            elapsed_ms=(time.perf_counter() - started) * 1000.0,
            preprocessing_ms=(preprocess_end - started) * 1000.0,
            inference_ms=(inference_end - preprocess_end) * 1000.0,
            model_loading_ms=self.model_loading_ms,
            vocabulary_size=self.vocabulary.size,
            blank_index=self.vocabulary.blank_index,
            warnings=tuple(warnings),
        )


def get_recognizer(
    config: Mapping[str, Any] | None = None, checkpoint_path: str | Path | None = None
) -> LineRecognizer:
    """Return a cached recognizer so weights are not reloaded per request."""
    settings = dict(config or load_config())
    path = (
        Path(checkpoint_path)
        if checkpoint_path is not None
        else get_path(settings, "paths.model_dir") / str(settings["inference"]["checkpoint_name"])
    )
    key = str(path.resolve())
    if key not in _CACHE:
        _CACHE[key] = LineRecognizer(settings, path)
    return _CACHE[key]


def recognize_line(
    image: Any, config: Mapping[str, Any] | None = None, checkpoint_path: str | Path | None = None
) -> RecognitionResult:
    """Convenience function: recognize one line image using a cached engine."""
    return get_recognizer(config, checkpoint_path).recognize(image)


def reset_cache() -> None:
    """Clear cached recognizers (mainly for tests)."""
    _CACHE.clear()
