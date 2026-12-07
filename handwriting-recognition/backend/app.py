"""FastAPI application factory for Pen2Pixel."""

from __future__ import annotations

import uuid
from typing import Any, Mapping

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles

from api.errors import ApiError
from api.routes import router
from api.schemas import ErrorResponse
from backend.inference import InferenceService
from config import get_path, load_config
from utils.logging_config import configure_logging


def _error_response(status_code: int, code: str, message: str, request_id: str, details=None) -> JSONResponse:
    payload = ErrorResponse(
        error={"code": code, "message": message, "details": details},
        request_id=request_id,
    )
    return JSONResponse(status_code=status_code, content=payload.model_dump())


def create_app(
    config: Mapping[str, Any] | None = None,
    inference_service: InferenceService | None = None,
) -> FastAPI:
    """Create a configured FastAPI app with no training side effects."""
    settings = dict(config or load_config())
    logger = configure_logging(settings)
    app = FastAPI(
        title="Pen2Pixel API",
        description="Handwritten text-line recognition API",
        version="0.1.0",
    )
    app.state.config = settings
    app.state.logger = logger
    app.state.inference_service = inference_service or InferenceService(settings)

    origins = list(settings["api"].get("cors_origins", []))
    if origins:
        app.add_middleware(
            CORSMiddleware,
            allow_origins=origins,
            allow_methods=["GET", "POST"],
            allow_headers=["*"],
        )

    @app.exception_handler(ApiError)
    async def api_error_handler(request: Request, exc: ApiError) -> JSONResponse:
        request_id = request.headers.get("x-request-id", str(uuid.uuid4()))
        return _error_response(exc.status_code, exc.code, exc.message, request_id, exc.details)

    @app.exception_handler(RequestValidationError)
    async def validation_error_handler(request: Request, exc: RequestValidationError) -> JSONResponse:
        request_id = request.headers.get("x-request-id", str(uuid.uuid4()))
        logger.warning("request %s failed validation: %s", request_id, exc.errors())
        return _error_response(422, "INVALID_REQUEST", "Request validation failed", request_id)

    @app.exception_handler(Exception)
    async def unexpected_error_handler(request: Request, exc: Exception) -> JSONResponse:
        request_id = request.headers.get("x-request-id", str(uuid.uuid4()))
        logger.exception("request %s unexpected error", request_id)
        return _error_response(500, "INTERNAL_ERROR", "An internal error occurred", request_id)

    app.include_router(router)

    frontend_dist = get_path(settings, "paths.frontend_dist")
    if frontend_dist.is_dir():
        app.mount("/", StaticFiles(directory=str(frontend_dist), html=True), name="frontend")

    return app


app = create_app()
