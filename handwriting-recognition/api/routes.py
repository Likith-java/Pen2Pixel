"""FastAPI routes for Pen2Pixel inference."""

from __future__ import annotations

import uuid

from fastapi import APIRouter, File, Request, UploadFile

from api.errors import ApiError
from api.schemas import (
    ConfigResponse,
    HealthResponse,
    ModelInfoResponse,
    PredictionMetadata,
    PredictionResponse,
)
from inference.errors import CheckpointError, ImageValidationError, InferenceError

router = APIRouter()


@router.get("/health", response_model=HealthResponse)
def health(request: Request) -> HealthResponse:
    service = request.app.state.inference_service
    ready = service.is_ready()
    return HealthResponse(
        status="ok" if ready else "degraded",
        model_ready=ready,
        version=str(request.app.state.config.get("version", "unknown")),
    )


@router.get("/config", response_model=ConfigResponse)
def client_config(request: Request) -> ConfigResponse:
    config = request.app.state.config
    if not config["api"].get("expose_limits", True):
        raise ApiError(404, "NOT_FOUND", "Configuration is not exposed")
    upload = config["upload"]
    image = config["image"]
    return ConfigResponse(
        max_bytes=int(upload["max_bytes"]),
        allowed_mime_types=list(upload["allowed_mime_types"]),
        min_width_px=int(image["min_width_px"]),
        max_width_px=int(image["max_width_px"]),
        min_height_px=int(image["min_height_px"]),
        max_height_px=int(image["max_height_px"]),
    )


@router.get("/model-info", response_model=ModelInfoResponse)
def model_info(request: Request) -> ModelInfoResponse:
    service = request.app.state.inference_service
    try:
        info = service.model_info()
    except CheckpointError as exc:
        request.app.state.logger.warning("model-info unavailable: %s", exc)
        raise ApiError(503, "MODEL_UNAVAILABLE", "Model metadata is not available") from exc
    return ModelInfoResponse(**info)


@router.post("/predict", response_model=PredictionResponse)
async def predict(request: Request, file: UploadFile = File(...)) -> PredictionResponse:
    request_id = str(uuid.uuid4())
    config = request.app.state.config
    service = request.app.state.inference_service
    logger = request.app.state.logger
    max_bytes = int(config["upload"]["max_bytes"])
    allowed = set(config["upload"]["allowed_mime_types"])

    content = await file.read(max_bytes + 1)
    if len(content) > max_bytes:
        logger.warning("request %s rejected: upload too large", request_id)
        raise ApiError(413, "FILE_TOO_LARGE", "Uploaded file exceeds the configured size limit")
    if not content:
        raise ApiError(422, "EMPTY_UPLOAD", "Uploaded file is empty")
    if file.content_type not in allowed:
        raise ApiError(415, "UNSUPPORTED_MEDIA_TYPE", "Unsupported image content type")

    try:
        result = service.recognize(content)
    except ImageValidationError as exc:
        message = str(exc)
        code = "UNSUPPORTED_IMAGE" if "unsupported" in message.lower() else "INVALID_IMAGE"
        status = 415 if code == "UNSUPPORTED_IMAGE" else 422
        logger.warning("request %s rejected by image validation: %s", request_id, message)
        raise ApiError(status, code, "Uploaded image could not be validated") from exc
    except CheckpointError as exc:
        logger.error("request %s model unavailable: %s", request_id, exc)
        raise ApiError(503, "MODEL_UNAVAILABLE", "Recognition model is not available") from exc
    except InferenceError as exc:
        logger.error("request %s inference failed: %s", request_id, exc)
        raise ApiError(500, "INFERENCE_FAILED", "Recognition could not be completed") from exc

    metadata = PredictionMetadata(
        elapsed_ms=result.elapsed_ms,
        preprocessing_ms=result.preprocessing_ms,
        inference_ms=result.inference_ms,
        model_loading_ms=result.model_loading_ms,
        request_id=result.request_id,
        warnings=list(result.warnings),
    )
    logger.info("request %s completed in %.1f ms", request_id, result.elapsed_ms)
    return PredictionResponse(
        text=result.text,
        request_id=result.request_id,
        model_id=result.model_id,
        metadata=metadata,
    )
