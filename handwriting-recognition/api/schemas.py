"""API request/response schemas."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field


class HealthResponse(BaseModel):
    success: bool = True
    status: str
    model_ready: bool
    version: str


class ConfigResponse(BaseModel):
    success: bool = True
    max_bytes: int
    allowed_mime_types: list[str]
    min_width_px: int
    max_width_px: int
    min_height_px: int
    max_height_px: int


class ModelInfoResponse(BaseModel):
    success: bool = True
    model_id: str
    architecture: str
    vocab_size: int
    blank_index: int
    unknown_token: str
    parameter_count: int | None = None
    dataset_source: str | None = None
    writer_ids_available: bool = False
    torch_version: str | None = None
    python_version: str | None = None


class PredictionMetadata(BaseModel):
    elapsed_ms: float
    preprocessing_ms: float
    inference_ms: float
    model_loading_ms: float
    request_id: str
    warnings: list[str] = Field(default_factory=list)


class PredictionResponse(BaseModel):
    success: bool = True
    text: str
    request_id: str
    model_id: str
    metadata: PredictionMetadata
    error: None = None


class ErrorDetail(BaseModel):
    code: str
    message: str
    details: dict[str, Any] | None = None


class ErrorResponse(BaseModel):
    success: bool = False
    error: ErrorDetail
    request_id: str
