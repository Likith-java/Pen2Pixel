# Pen2Pixel — Final QA Report

**Date:** 2026-12-07
**Scope:** End-to-end integration, unit/edge-case testing, performance, security review and code review.
**Verdict:** The application stack is functionally integrated and API/security checks pass, but the system is **NOT production-ready** because the trained CTC model is effectively untrained and writer-independent evaluation is unverifiable with the current dataset mirror.

## 1. Tests executed and actual results

| Suite / command | Result |
|---|---|
| `.venv\Scripts\python.exe -m pytest -q` | **59 passed**, 1 benign Starlette/httpx deprecation warning |
| `npm test` (Vitest unit suite) | **10 passed, 1 skipped** (E2E skipped without API base URL) |
| `npm test -- src/App.integration.test.jsx` with live uvicorn + `VITE_API_BASE_URL` | **1 passed** — real IAM image through React UI → FastAPI → inference → rendered textarea |
| `npm run build` | Successful (228.29 kB JS, 4.53 kB CSS) |
| `npm audit --audit-level=high` | **0 vulnerabilities** |
| `.venv\Scripts\python.exe -m pip check` | `No broken requirements found.` |
| Real uvicorn smoke test | `/` 200 (Pen2Pixel title), `/health` ok, `/config` max_bytes 10,485,760, OpenAPI paths present |
| `.venv\Scripts\python.exe scripts/qa_performance.py` | Completed; see §4 |

One warning is known: Starlette deprecates using `httpx` with `TestClient` in favour of `httpx2`. It does not affect runtime behaviour.

## 2. End-to-end integration

Verified flow:

`React App (jsdom)` → `POST http://127.0.0.1:8767/predict` → `FastAPI /predict` → `InferenceService` → `LineRecognizer` → `validate_image` → shared preprocessing → `CRNNCTC` → greedy CTC decode → JSON response → **editable textarea rendered in React**.

Input: an actual IAM line image exported from the downloaded Hugging Face parquet test split (`reports/fixtures/real_iam_line.png`, 36,600 bytes, gitignored). The response was genuine model output (empty string from the under-trained model), not fabricated data.

## 3. Edge-case behaviour

| Case | Expected and observed behaviour |
|---|---|
| Blank image | Rejected by `ImageValidationError` (variance below threshold) |
| Corrupt image bytes | Rejected by `ImageValidationError` |
| Very narrow / low-resolution image | Rejected by minimum dimension checks |
| Very wide image (3,000 px) | Accepted by upload limits but rejected by preprocessing width cap as `InferenceError`; not silently cropped |
| Rotated image | Accepted; prediction returns a string without crashing |
| Noisy image | Accepted; prediction returns a string without crashing |
| Unsupported format (BMP) | Rejected by MIME/format validation |
| Oversized upload | HTTP 413 `FILE_TOO_LARGE` before inference |
| Missing checkpoint | `CheckpointError`; API maps to HTTP 503 `MODEL_UNAVAILABLE` |
| All-blank model output | Greedy decoder returns an empty string; no fake text |

## 4. Performance observations

Measured on CPU with one real 36,600-byte IAM line PNG:

| Metric | Actual value |
|---|---:|
| Model initialization | 21.0 ms |
| Direct single-image inference (preprocess + model + decode) | 45.8 ms |
| API `POST /predict` response time | 222.3 ms |
| Peak Python `tracemalloc` during API call | 7.71 MB |
| Model parameters | 228,619 |

Memory is Python allocation peak only, **not** total process RSS; native PyTorch/OpenCV allocations are excluded. No latency SLO or GPU claim is made.

## 5. Security review

| Area | Finding |
|---|---|
| Upload validation | Size limit, declared MIME and actual decoded image all validated; dimensions validated twice (client + server) |
| Temporary files | None created for uploads; bytes processed in memory via `BytesIO` |
| Path traversal | No client-controlled path reaches the filesystem; API only accepts file bytes |
| Dependency vulnerabilities | `npm audit` 0 vulnerabilities; `pip check` clean; `pip-audit` not installed, so no Python CVE scan was performed |
| CORS | Empty `api.cors_origins` by default → no permissive CORS middleware |
| Error messages | Generic client messages; internals logged with request IDs only |
| Checkpoint loading | `torch.load(..., weights_only=True)` with architecture, vocabulary, parameter-count and state validation |
| Authentication | Not added, consistent with approved product requirements |

No critical unresolved security issue was found in the reviewed paths.

## 6. Code review

- **Unused imports found and fixed:** `hashlib` in `dataset/iam.py`, `sys` in `training/mnist_digit.py`, `CRNNCTC` in `tests/test_line_ctc.py`.
- **Hard-coded values:** operational paths/limits are config-driven; remaining constants are IDX magic numbers, magic offsets and model architecture constants.
- **Unused dependencies:** `pandas` and `scikit-learn` remain in optional requirements but have no imports; `torchvision` is used only by the optional EMNIST script. Documented, not removed because they are explicitly optional.
- **Naming / type hints:** new modules use descriptive names and type hints.
- **Exception handling:** typed errors at inference/API boundaries with generic public messages.
- **Circular imports:** none detected; inference has no `training.*` imports (verified by subprocess test).
- **Test gaps addressed:** added 7 edge-case tests and a real E2E frontend/API test.

## 7. Bugs discovered and fixed during QA

1. **E2E multipart incompatibility (test harness):** jsdom `FormData`/`File` with Node's built-in `fetch` produced a body FastAPI could not parse (`422 Field required`). Fixed by using undici `fetch`/`FormData` and `node:buffer` `File` in the integration test only. Production browser behaviour was unaffected.
2. **Unused imports:** three confirmed unused imports removed.
3. **E2E test gating:** integration test now skips unless `VITE_API_BASE_URL` is set, so the default `npm test` is self-contained.

## 8. Remaining risks and deployment blockers

**Blockers to production readiness:**

1. The selected CTC checkpoint is effectively untrained (CER 0.9890, WER 0.9999, exact match 0.0000 on the HF test split). It must not be presented as a working recognizer.
2. Writer-independent evaluation cannot be verified: the Hugging Face mirror has no writer IDs. Official IAM with `writers.txt` is required for defensible metrics.
3. The HF mirror's `MIT` tag conflicts with original IAM non-commercial research terms; licensing must be confirmed before broader use.

**Other risks:**

- CPU-only; no GPU claim or large-scale throughput validation.
- Python CVE scanning unavailable (`pip-audit` not installed).
- Starlette/httpx `TestClient` deprecation warning.
- No authentication (accepted for the current research prototype).

## 9. Acceptance criteria

| Criterion | Status |
|---|---|
| End-to-end workflow works | PASS (real IAM image, real API, genuine output) |
| Critical unit and integration tests pass | PASS (59 Python + 10 UI + 1 E2E) |
| Failure cases behave correctly | PASS (7 edge-case tests + API error tests) |
| No critical unresolved security issue | PASS (within reviewed scope) |
| QA report reflects actual execution | PASS |
| System production-ready | **NO** — model quality and writer-independence blockers remain |

**Final QA verdict:** the engineering stack is integrated and tested; the ML product is not ready for production or performance claims.
