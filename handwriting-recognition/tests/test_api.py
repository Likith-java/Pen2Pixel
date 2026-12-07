"""FastAPI endpoint tests with isolated stubs plus one real-checkpoint integration test."""

from __future__ import annotations

import io
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
from fastapi.testclient import TestClient
from PIL import Image

from backend.app import create_app
from config import get_path, load_config
from inference import RecognitionResult
from inference.errors import ImageValidationError, InferenceError

REPO_ROOT = Path(__file__).resolve().parents[2]


def _png(width: int = 600, height: int = 128) -> bytes:
    array = np.full((height, width), 255, dtype=np.uint8)
    array[30:95, 40 : width - 40] = 20
    buffer = io.BytesIO()
    Image.fromarray(array, mode="L").save(buffer, format="PNG")
    return buffer.getvalue()


class StubService:
    def __init__(self, ready: bool = True, text: str = "HELLO", error: Exception | None = None) -> None:
        self.ready = ready
        self.text = text
        self.error = error

    def is_ready(self) -> bool:
        return self.ready

    def model_info(self) -> dict:
        return {
            "model_id": "stubmodel",
            "architecture": "cnn_bilstm_ctc",
            "vocab_size": 42,
            "blank_index": 42,
            "unknown_token": "?",
            "parameter_count": 100,
            "dataset_source": "stub",
            "writer_ids_available": False,
            "torch_version": "test",
            "python_version": "test",
        }

    def recognize(self, image_bytes: bytes) -> RecognitionResult:
        if self.error is not None:
            raise self.error
        return RecognitionResult(
            text=self.text,
            request_id="request-1",
            model_id="stubmodel",
            elapsed_ms=1.0,
            preprocessing_ms=0.5,
            inference_ms=0.4,
            model_loading_ms=0.1,
            vocabulary_size=42,
            blank_index=42,
        )


def test_health_endpoint() -> None:
    client = TestClient(create_app(inference_service=StubService()))
    response = client.get("/health")
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ok"
    assert body["model_ready"] is True
    assert body["success"] is True


def test_model_info_endpoint() -> None:
    client = TestClient(create_app(inference_service=StubService()))
    response = client.get("/model-info")
    assert response.status_code == 200
    body = response.json()
    assert body["model_id"] == "stubmodel"
    assert body["blank_index"] == 42
    assert "path" not in str(body).lower()


def test_valid_upload_response_schema() -> None:
    client = TestClient(create_app(inference_service=StubService()))
    response = client.post("/predict", files={"file": ("line.png", _png(), "image/png")})
    assert response.status_code == 200
    body = response.json()
    assert body["success"] is True
    assert body["text"] == "HELLO"
    assert body["request_id"] == "request-1"
    assert set(body["metadata"]) >= {"elapsed_ms", "preprocessing_ms", "inference_ms", "warnings"}


def test_invalid_upload_returns_structured_error() -> None:
    service = StubService(error=ImageValidationError("unsupported image format: BMP"))
    client = TestClient(create_app(inference_service=service))
    response = client.post("/predict", files={"file": ("line.png", b"bad", "image/png")})
    assert response.status_code == 415
    body = response.json()
    assert body["success"] is False
    assert body["error"]["code"] == "UNSUPPORTED_IMAGE"


def test_oversized_upload_is_rejected() -> None:
    config = load_config(overrides={"upload": {"max_bytes": 10}})
    client = TestClient(create_app(config=config, inference_service=StubService()))
    response = client.post("/predict", files={"file": ("line.png", b"x" * 20, "image/png")})
    assert response.status_code == 413
    assert response.json()["error"]["code"] == "FILE_TOO_LARGE"


def test_inference_failure_is_generic() -> None:
    client = TestClient(create_app(inference_service=StubService(error=InferenceError("boom"))))
    response = client.post("/predict", files={"file": ("line.png", _png(), "image/png")})
    assert response.status_code == 500
    assert response.json()["error"]["message"] == "Recognition could not be completed"
    assert "boom" not in response.text


def test_openapi_documents_endpoints() -> None:
    client = TestClient(create_app(inference_service=StubService()))
    paths = client.get("/openapi.json").json()["paths"]
    assert {"/health", "/model-info", "/predict"}.issubset(paths)


def test_api_startup_does_not_import_training() -> None:
    env = dict(os.environ)
    env["PYTHONPATH"] = str(REPO_ROOT / "handwriting-recognition")
    result = subprocess.run(
        [sys.executable, "-c", "import backend.app, sys; print([m for m in sys.modules if m.startswith('training')])"],
        cwd=REPO_ROOT,
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "[]"


def test_config_endpoint() -> None:
    client = TestClient(create_app(inference_service=StubService()))
    response = client.get('/config')
    assert response.status_code == 200
    body = response.json()
    assert body['max_bytes'] == load_config()['upload']['max_bytes']
    assert body['allowed_mime_types'] == ['image/png', 'image/jpeg']


def test_frontend_bundle_is_served_when_built() -> None:
    import pytest

    config = load_config()
    if not get_path(config, 'paths.frontend_dist').is_dir():
        pytest.skip('frontend bundle has not been built')
    client = TestClient(create_app(config=config, inference_service=StubService()))
    response = client.get('/')
    assert response.status_code == 200
    assert 'Pen2Pixel' in response.text


def test_integration_with_real_checkpoint_when_available() -> None:
    config = load_config()
    checkpoint = get_path(config, "paths.model_dir") / str(config["inference"]["checkpoint_name"])
    if not checkpoint.is_file():
        import pytest

        pytest.skip("no real checkpoint available")
    from backend.inference import InferenceService

    client = TestClient(create_app(config=config, inference_service=InferenceService(config)))
    response = client.post("/predict", files={"file": ("line.png", _png(), "image/png")})
    assert response.status_code == 200
    assert isinstance(response.json()["text"], str)
