# Pen2Pixel FastAPI Backend

## Run

```powershell
cd handwriting-recognition
..\.venv\Scripts\python.exe -m uvicorn backend.app:app --host 127.0.0.1 --port 8000
```

Interactive OpenAPI docs: `http://127.0.0.1:8000/docs`

## Architecture

| Layer | Module | Responsibility |
|---|---|---|
| App factory | `backend/app.py` | FastAPI app, CORS, config, logging, exception handlers |
| Routes | `api/routes.py` | HTTP endpoints only; no model or preprocessing logic |
| Schemas | `api/schemas.py` | Pydantic request/response models |
| Errors | `api/errors.py` | Typed `ApiError` |
| Service | `backend/inference.py` | Model lifecycle and API-friendly operations |
| Inference engine | `inference/` | Standalone prediction engine (no training imports) |

Model architecture and training code are never imported by route handlers or at API startup (verified by a subprocess test).

## Endpoints

### `GET /health`

```json
{"success": true, "status": "ok", "model_ready": true, "version": "1"}
```

`status` is `degraded` when the configured checkpoint is absent. No filesystem paths are returned.

### `GET /model-info`

Returns non-sensitive metadata: `model_id`, `architecture`, `vocab_size`, `blank_index`, `unknown_token`, `parameter_count`, `dataset_source`, `writer_ids_available`, `torch_version`, `python_version`.

If no checkpoint is available: HTTP 503 with `error.code = MODEL_UNAVAILABLE`.

### `POST /predict`

Multipart form field: `file` (PNG or JPEG).

Success:

```json
{
  "success": true,
  "text": "RECOGNIZED TEXT",
  "request_id": "...",
  "model_id": "...",
  "metadata": {
    "elapsed_ms": 0.0,
    "preprocessing_ms": 0.0,
    "inference_ms": 0.0,
    "model_loading_ms": 0.0,
    "request_id": "...",
    "warnings": []
  }
}
```

No confidence score is returned: the CTC baseline does not produce a meaningful calibrated confidence value.

## Error format

```json
{"success": false, "error": {"code": "FILE_TOO_LARGE", "message": "...", "details": null}, "request_id": "..."}
```

| Status | Code | Cause |
|---:|---|---|
| 413 | `FILE_TOO_LARGE` | Upload exceeds `upload.max_bytes` |
| 415 | `UNSUPPORTED_MEDIA_TYPE` | Declared content type not allowed |
| 415 | `UNSUPPORTED_IMAGE` | Decoded format not PNG/JPEG |
| 422 | `EMPTY_UPLOAD` | Empty upload |
| 422 | `INVALID_IMAGE` | Bad dimensions, corrupt data or blank image |
| 422 | `INVALID_REQUEST` | FastAPI schema validation failure |
| 500 | `INFERENCE_FAILED` | Prediction failed |
| 500 | `INTERNAL_ERROR` | Unexpected server error |
| 503 | `MODEL_UNAVAILABLE` | Checkpoint missing or corrupt |

Server internals, stack traces and paths are never returned; they are logged with a request ID.

## Security and validation

- Size limit from config (`upload.max_bytes`), checked before inference.
- Declared MIME checked, then actual image validated by Pillow/OpenCV.
- Dimensions and blank-image variance checked by the inference engine.
- Uploaded bytes are processed in memory — no temporary files are written.
- CORS origins come from `api.cors_origins` (empty by default = no CORS middleware).
- No authentication added (not justified by approved product requirements).

## Verified startup

A real uvicorn smoke test returned:

- `/health` → `status=ok`, `model_ready=true`
- `/model-info` → `model_id=ac58f9ce999b`, `architecture=cnn_bilstm_ctc`
- `/openapi.json` → `/health`, `/model-info`, `/predict`

## Limitations

The current checkpoint is effectively untrained (`reports/ctc_error_analysis.md`), so predictions are not useful recognition output yet. Writer-independent evaluation remains unverifiable with the HF mirror.
