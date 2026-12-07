# Deployment Guide

## Chosen approach

A single-process Python deployment:

- **FastAPI** serves `/health`, `/model-info`, `/config`, `/predict` and OpenAPI docs.
- **Uvicorn** is the ASGI server.
- A pinned **Python 3.13.2** virtual environment holds runtime dependencies.
- The trained **CTC checkpoint** lives in `handwriting-recognition/models/saved/` (gitignored).
- The React production bundle in `handwriting-recognition/frontend/dist` is served by FastAPI at `/` when present; no separate static host is required.

**No Docker, Kubernetes, MLflow or cloud infrastructure** was added. Docker would add build/distribution overhead without solving a project blocker; the app is a research prototype with a local artifact and a CPU-only runtime.

## Setup

```powershell
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r handwriting-recognition/requirements.txt -r handwriting-recognition/requirements-dev.txt
cd handwriting-recognition\frontend
npm ci
npm run build
cd ..\..
.venv\Scripts\python.exe scripts/verify_model_artifact.py ctc_improved
```

`npm ci` requires `frontend/package-lock.json`. The frontend build is optional for API-only deployment; without `dist/`, only the API is served.

## Run

```powershell
cd handwriting-recognition
..\.venv\Scripts\python.exe -m uvicorn backend.app:app --host 127.0.0.1 --port 8000
```

Open `http://127.0.0.1:8000/` for the UI and `/docs` for OpenAPI.

## Configuration and secrets

- All settings come from `configs/default.yaml`.
- Override nested keys with `PEN2PIXEL__SECTION__KEY`, e.g. `PEN2PIXEL__UPLOAD__MAX_BYTES=5242880`.
- Override the whole file with `PEN2PIXEL_CONFIG`.
- `inference.checkpoint_name` selects the model artifact; `paths.model_dir` controls its directory.
- `.env` files are ignored and not auto-loaded. No secrets exist in the repository; see `.env.example` for safe overrides.
- CORS is empty by default. Add explicit origins via `PEN2PIXEL__API__CORS_ORIGINS` only when needed.

## Health checks

| Endpoint | Expected |
|---|---|
| `GET /health` | `status: ok`, `model_ready: true` when checkpoint exists |
| `GET /model-info` | model ID, architecture, vocab size, parameter count; no paths |
| `GET /config` | client upload limits |
| `POST /predict` | multipart PNG/JPEG → JSON recognition result |

## Clean-environment verification (2026-12-07)

A fresh virtual environment was created in a temporary directory, dependencies installed from the pinned requirements, and the documented commands executed:

| Check | Result |
|---|---|
| Python version | 3.13.2 |
| `pip check` | No broken requirements found |
| `ruff check handwriting-recognition scripts` | All checks passed (critical rules) |
| Import smoke check | `imports ok` |
| `pytest -m "not dataset and not integration"` | 54 passed, 5 deselected |
| `npm ci` | 85 packages, 0 vulnerabilities (jsdom prints a non-fatal Node engine warning on Node 24.11) |
| `npm test` | 10 passed, 1 skipped (E2E gated) |
| `npm run build` | Successful |
| Real frontend→API E2E with live uvicorn | 1 passed |

The CI workflow mirrors these checks and intentionally excludes tests that require local datasets or checkpoints.

## Deployment blockers

The selected CTC checkpoint is experimentally untrained and writer-independent evaluation is unverifiable with the HF mirror. This deployment is suitable for integration demos and further research, **not** for production recognition claims. See `reports/FINAL_QA_REPORT.md`.
