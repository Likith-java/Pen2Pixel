"""Edge-case behaviour tests for the inference path."""

from __future__ import annotations

import io

import numpy as np
import pytest
import torch
from PIL import Image

from config import load_config
from inference import LineRecognizer
from inference.errors import CheckpointError, ImageValidationError, InferenceError
from models.crnn_ctc_model import CRNNCTC
from models.decoding import greedy_decode, greedy_decode_batch
from models.vocab import CTCVocabulary


def _checkpoint(tmp_path):
    config = load_config()
    vocab = CTCVocabulary.from_config(config)
    model = CRNNCTC(
        len(vocab.chars),
        config["model"]["cnn_channels"],
        int(config["model"]["lstm_hidden_size"]),
        0.0,
    )
    payload = {
        "model_state_dict": model.state_dict(),
        "vocab": vocab.to_dict(),
        "config": config,
        "model_config": {
            "architecture": "crnn_ctc",
            "parameter_count": sum(int(p.numel()) for p in model.parameters()),
        },
        "metadata": {"device": "cpu"},
    }
    path = tmp_path / "edge.pt"
    torch.save(payload, path)
    return path


def _png(array: np.ndarray) -> bytes:
    buffer = io.BytesIO()
    Image.fromarray(array, mode="L").save(buffer, format="PNG")
    return buffer.getvalue()


def test_blank_and_corrupt_images_are_rejected(tmp_path) -> None:
    engine = LineRecognizer(checkpoint_path=_checkpoint(tmp_path))
    with pytest.raises(ImageValidationError):
        engine.recognize(_png(np.zeros((128, 600), dtype=np.uint8)))
    with pytest.raises(ImageValidationError):
        engine.recognize(b"corrupt")


def test_small_narrow_and_low_resolution_images_are_rejected(tmp_path) -> None:
    engine = LineRecognizer(checkpoint_path=_checkpoint(tmp_path))
    with pytest.raises(ImageValidationError):
        engine.recognize(np.full((8, 8), 128, dtype=np.uint8))
    with pytest.raises(ImageValidationError):
        engine.recognize(np.full((4, 600), 128, dtype=np.uint8))


def test_very_wide_image_is_reported_not_silently_cropped(tmp_path) -> None:
    engine = LineRecognizer(checkpoint_path=_checkpoint(tmp_path))
    with pytest.raises(InferenceError):
        engine.recognize(np.full((128, 3000), 128, dtype=np.uint8))


def test_rotated_and_noisy_images_do_not_crash(tmp_path) -> None:
    engine = LineRecognizer(checkpoint_path=_checkpoint(tmp_path))
    base = np.full((128, 600), 255, dtype=np.uint8)
    base[30:95, 40:560] = 30
    rotated = np.array(Image.fromarray(base, mode="L").rotate(3, fillcolor=255), dtype=np.uint8)
    noisy = np.clip(base.astype(np.int16) + np.random.default_rng(0).normal(0, 8, base.shape), 0, 255).astype(np.uint8)
    assert isinstance(engine.recognize(_png(rotated)).text, str)
    assert isinstance(engine.recognize(_png(noisy)).text, str)


def test_unsupported_format_is_rejected(tmp_path) -> None:
    engine = LineRecognizer(checkpoint_path=_checkpoint(tmp_path))
    buffer = io.BytesIO()
    Image.fromarray(np.full((128, 600), 128, dtype=np.uint8), mode="L").save(buffer, format="BMP")
    with pytest.raises(ImageValidationError):
        engine.recognize(buffer.getvalue())


def test_missing_checkpoint_is_reported(tmp_path) -> None:
    with pytest.raises(CheckpointError):
        LineRecognizer(checkpoint_path=tmp_path / "missing.pt")


def test_all_blank_model_output_decodes_to_empty_string() -> None:
    vocab = CTCVocabulary.from_config(load_config())
    logits = torch.full((6, vocab.size), -100.0)
    logits[:, vocab.blank_index] = 0.0
    assert greedy_decode(logits, vocab.chars, vocab.blank_index) == ""
    assert greedy_decode_batch(logits.unsqueeze(0), vocab.chars, vocab.blank_index) == [""]
