"""Inference service layer for the API (no training imports)."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping

from config import get_path, load_config
from inference import LineRecognizer, get_recognizer
from inference.errors import CheckpointError


class InferenceService:
    """Owns model lifecycle and exposes API-friendly operations."""

    def __init__(
        self,
        config: Mapping[str, Any] | None = None,
        recognizer: LineRecognizer | None = None,
    ) -> None:
        self.config = dict(config or load_config())
        self._recognizer = recognizer

    @property
    def checkpoint_path(self) -> Path:
        return get_path(self.config, "paths.model_dir") / str(self.config["inference"]["checkpoint_name"])

    def is_ready(self) -> bool:
        """Report readiness without forcing a model load."""
        return self._recognizer is not None or self.checkpoint_path.is_file()

    @property
    def recognizer(self) -> LineRecognizer:
        if self._recognizer is None:
            if not self.checkpoint_path.is_file():
                raise CheckpointError("model checkpoint is not available")
            self._recognizer = get_recognizer(self.config, self.checkpoint_path)
        return self._recognizer

    def recognize(self, image_bytes: bytes) -> Any:
        """Run inference and return the structured recognition result."""
        return self.recognizer.recognize(image_bytes)

    def model_info(self) -> dict[str, Any]:
        """Return non-sensitive model metadata for the API."""
        engine = self.recognizer
        metadata = engine.metadata
        return {
            "model_id": engine.model_id,
            "architecture": "cnn_bilstm_ctc",
            "vocab_size": engine.vocabulary.size,
            "blank_index": engine.vocabulary.blank_index,
            "unknown_token": engine.vocabulary.unknown_token,
            "parameter_count": metadata.get("parameter_count"),
            "dataset_source": metadata.get("dataset_source"),
            "writer_ids_available": metadata.get("writer_ids_available", False),
            "torch_version": metadata.get("torch"),
            "python_version": metadata.get("python"),
        }
