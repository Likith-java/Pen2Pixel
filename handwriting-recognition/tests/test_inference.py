"""Standalone inference engine tests (no training imports)."""

from __future__ import annotations

import io

import numpy as np
import pytest
import torch
from PIL import Image

from config import load_config
from inference import LineRecognizer, get_recognizer, recognize_line, reset_cache
from inference.errors import CheckpointError, ImageValidationError, VocabularyMismatchError
from models.crnn_ctc_model import CRNNCTC
from models.vocab import CTCVocabulary


def _png(width: int = 600, height: int = 128) -> bytes:
    array = np.full((height, width), 255, dtype=np.uint8)
    array[30:95, 40 : width - 40] = 30
    buffer = io.BytesIO()
    Image.fromarray(array, mode="L").save(buffer, format="PNG")
    return buffer.getvalue()


def _checkpoint(tmp_path, config=None, architecture="crnn_ctc", vocab=None):
    config = dict(config or load_config())
    vocabulary = vocab or CTCVocabulary.from_config(config)
    model = CRNNCTC(
        len(vocabulary.chars),
        config["model"]["cnn_channels"],
        int(config["model"]["lstm_hidden_size"]),
        0.0,
    )
    count = sum(int(parameter.numel()) for parameter in model.parameters())
    payload = {
        "model_state_dict": model.state_dict(),
        "vocab": vocabulary.to_dict(),
        "config": config,
        "model_config": {"architecture": architecture, "parameter_count": count},
        "metadata": {"device": "cpu"},
    }
    path = tmp_path / "test_ctrnn.pt"
    torch.save(payload, path)
    return path


@pytest.fixture(autouse=True)
def _clear_cache():
    reset_cache()
    yield
    reset_cache()


def test_valid_prediction_output_and_cpu(tmp_path) -> None:
    checkpoint = _checkpoint(tmp_path)
    result = recognize_line(_png(), checkpoint_path=checkpoint)
    output = result.to_dict()
    assert isinstance(output["text"], str)
    assert output["blank_index"] == len(CTCVocabulary.from_config(load_config()).chars)
    assert output["model_id"]
    assert output["elapsed_ms"] >= 0
    assert output["preprocessing_ms"] >= 0
    assert output["inference_ms"] >= 0


def test_repeatable_and_cached(tmp_path) -> None:
    checkpoint = _checkpoint(tmp_path)
    first = recognize_line(_png(), checkpoint_path=checkpoint)
    second = recognize_line(_png(), checkpoint_path=checkpoint)
    assert first.text == second.text
    assert first.request_id != second.request_id
    assert get_recognizer(checkpoint_path=checkpoint) is get_recognizer(checkpoint_path=checkpoint)


def test_invalid_inputs(tmp_path) -> None:
    checkpoint = _checkpoint(tmp_path)
    engine = LineRecognizer(checkpoint_path=checkpoint)
    with pytest.raises(ImageValidationError):
        engine.recognize(b"not an image")
    with pytest.raises(ImageValidationError):
        engine.recognize(np.zeros((8, 8), dtype=np.uint8))
    with pytest.raises(ImageValidationError):
        engine.recognize(np.zeros((128, 600), dtype=np.uint8))
    bmp = io.BytesIO()
    Image.fromarray(np.full((128, 600), 255, dtype=np.uint8), mode="L").save(bmp, format="BMP")
    with pytest.raises(ImageValidationError):
        engine.recognize(bmp.getvalue())


def test_checkpoint_errors(tmp_path) -> None:
    with pytest.raises(CheckpointError):
        LineRecognizer(checkpoint_path=tmp_path / "missing.pt")
    corrupt = tmp_path / "corrupt.pt"
    corrupt.write_bytes(b"not a checkpoint")
    with pytest.raises(CheckpointError):
        LineRecognizer(checkpoint_path=corrupt)
    with pytest.raises(CheckpointError):
        LineRecognizer(checkpoint_path=_checkpoint(tmp_path, architecture="unknown_arch"))

    expected = load_config(overrides={"model": {"vocab": ["A", "B", "?"]}})
    with pytest.raises(VocabularyMismatchError):
        LineRecognizer(expected, checkpoint_path=_checkpoint(tmp_path))
