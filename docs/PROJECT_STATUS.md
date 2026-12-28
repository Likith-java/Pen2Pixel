# Pen2Pixel — Project Status

**Last updated:** 2026-11-25
**Status values:** NOT STARTED · IN PROGRESS · COMPLETED · BLOCKED

This document tracks milestones against their acceptance criteria. A milestone is marked COMPLETED only when its stated acceptance criteria have been verified. Milestone numbering and scope beyond M0 are proposals and require owner approval.

---

## Milestone Tracker

| ID | Milestone | Status | Acceptance criteria | Notes |
|---|---|---|---|---|
| M0 | Complete repository reconnaissance and technical audit | **COMPLETED** (awaiting owner approval to proceed) | Files inspected; no implementation overwritten; dataset presence verified; environment facts verified; documentation gaps identified; tracked git state unchanged; audit report generated | Report: `docs/REPOSITORY_AUDIT.md`. No commits made. New `docs/` files are untracked deliverables. |
| M1 | Requirements engineering and system architecture | **COMPLETED** (awaiting owner approval to proceed) | Recognition scope defined; character vs line distinguished; dataset roles defined; API/UI responsibilities clear; architecture documented; no implementation code added | Docs: `docs/REQUIREMENTS.md`, `docs/ARCHITECTURE.md`, `docs/DECISIONS.md`. |
| M2 | Development environment and project foundation | **COMPLETED** (awaiting owner approval to proceed) | Fresh setup works; dependencies install without conflicts; PyTorch CPU works; smoke tests pass; no premature dataset/model code | Docs: `docs/ENVIRONMENT_SETUP.md`. Final `pytest -q`: 7 passed. Python 3.13.2 used (3.11 absent); legacy venv left untouched. |
| M3 | Dataset engineering and data quality validation | **COMPLETED / APPROVED** (IAM acquisition BLOCKED pending owner) | Loaders work; integrity checks pass or report exceptions; IAM split integrity logic verified with synthetic fixtures; manifests reproducible; no leakage introduced; no fabricated statistics | MNIST real data validated (60k/10k); IAM manifests generated as blocked/empty; report at `reports/data_quality_report.md`. |
| M4 | Preprocessing pipeline and CRNN-CTC model architecture | **COMPLETED** (pending owner approval) | Shared deterministic preprocessing; variable-width padded batches; CNN+BiLSTM+CTC device-aware model; greedy CTC decode; no training | 22 tests passing; manifests regenerated with updated config hash. No dataset download or model training. |
| M4B | EDA and image preprocessing (user-labelled "Milestone 4"; distinct from M4 above) | **COMPLETED** (pending owner approval) | Figures from real samples; transformations justified; test data never augmented; no transcription mismatch; preprocessing tests pass | 27 tests passing; 5 MNIST figures generated; IAM EDA BLOCKED (data absent). |
| M5 | CNN-based handwritten digit recognition (supporting MNIST experiment) | **COMPLETED** (pending owner approval) | Training executes; checkpoint reloads; test metrics from actual predictions; misclassified samples inspectable; tests pass | Accuracy 0.9884 on 10,000 test samples; 31 tests passing. Explicitly not line recognition. |
| M6 | CNN-BiLSTM-CTC line recognition pipeline | **COMPLETED** (pending owner approval; real IAM training BLOCKED) | Forward pass works; CTC loss valid; CPU training executes; checkpoints resume; validation predictions generated; real measurements logged; IAM test never used | Synthetic IAM-format validation run completed; 35 tests passing. No IAM results claimed. |
| M7 | Model evaluation, error analysis and optimization | **COMPLETED** (writer-independent verification BLOCKED) | CER/WER/exact match correctly implemented; genuine predictions; controlled two-config comparison; test used once; limitations documented | CER 0.9890 / WER 0.9999 on 2,915 HF test lines; model effectively untrained. 37 tests passing. |
| M8 | Reusable handwriting inference engine | **COMPLETED** (pending owner approval) | Inference independent of training; safe checkpoint loading; cached predictions; typed errors; measured timings; tests pass | 41 tests passing; CPU benchmark recorded; no training imports in inference package. |
| M9 | FastAPI backend development | **COMPLETED** (pending owner approval) | API layers separated; three endpoints work; validation and error envelopes correct; real uvicorn startup verified; inference integrated; API tests pass; no training imports at startup | 50 tests passing; server smoke test returned health ok, model-info and OpenAPI paths. |
| M10 | Pen2Pixel React frontend | **COMPLETED** (pending owner approval) | Frontend works with real backend; output editable; no fake predictions; errors handled; desktop/mobile usable; UI tests pass | 10 Vitest tests + 52 pytest tests passing; production build served by FastAPI. |
| M11 | End-to-end integration and QA | **COMPLETED** (system NOT production-ready) | E2E workflow verified with real IAM image; critical tests pass; failure cases correct; no critical security issue in reviewed scope; QA report reflects execution | 59 Python + 10 UI + 1 real E2E tests passing. Blockers: untrained model, no writer IDs, license ambiguity. |
| M12 | Deployment, MLOps and professional documentation | **COMPLETED** (pending owner approval) | Install reproducible; API starts; artifacts verifiable; CI configured; docs match implementation; no fabricated metrics/screenshots; licensing documented | Clean-env verification passed; 54 CI-marked Python tests + 10 UI tests; artifact verification PASS for all 3 checkpoints. |
| M13 | Final engineering review and interview preparation | **COMPLETED** (review delivered; project itself NOT complete) | Audit written; prioritized findings recorded; 20 defence questions prepared; mock interview started; final summary included | `docs/FINAL_ENGINEERING_REVIEW.md`. Blockers unchanged: untrained CTC model, no writer IDs, licence conflict. |
| M14+ | Implementation milestones *(not yet defined)* | NOT STARTED | To be defined | — |

---

## M0 Verification Summary

- **Objective completed:** Full read-only audit of repository structure, implementation, datasets, environment, documentation, and git state.
- **Files created:** `docs/REPOSITORY_AUDIT.md`, `docs/PROJECT_STATUS.md`.
- **Files modified:** None (no pre-existing file was written).
- **Git state:** `main` at `c1a5d30`, clean tracked tree, synced with `origin/main`; no commit/reset/push; only new untracked `docs/` directory.
- **Environment facts:** Windows 11 (build 26200), i3-1115G4 (2C/4T), 7.65 GB RAM, 31.12 GB free disk, system Python 3.13.2, project venv broken (missing Python 3.11), PyTorch absent, CUDA unverified.
- **Datasets:** MNIST 4 IDX files present and structurally valid; IAM empty (`forms/`, `lines/`); EMNIST absent.
- **Key finding:** All application source files are 0 bytes; only `dataset/download_emnist.py` contains code.
- **Known limitations:** No dependency installation or dataset download was permitted, so no runtime verification of the ML stack was possible; CUDA status cannot be confirmed without PyTorch; dataset provenance/licensing not independently verified.
- **Remaining issues:** See §9 (Technical Risks) in the audit report.
- **Next action:** Await owner review and the Milestone 1 prompt.

---

## M1 Verification Summary

- **Objective completed:** Product definition, functional and non-functional requirements, ML requirements, dataset roles, system architecture (including Mermaid diagrams), and a technical decision log.
- **Files created:** `docs/REQUIREMENTS.md`, `docs/ARCHITECTURE.md`, `docs/DECISIONS.md`.
- **Files modified:** `docs/PROJECT_STATUS.md` only (this tracker).
- **Implementation code:** None added. No source, config, requirement, or test file was created or edited.
- **Git state:** `main` at `c1a5d30`; no commit/reset/push; tracked tree unchanged; all `docs/` files remain untracked deliverables.
- **Requirements decisions:** Text-line recognition baseline; character recognition distinct; MNIST supporting / IAM primary / EMNIST optional; FastAPI + plain HTML/CSS/JS; config-driven limits; CER primary metric; no invented SLOs or measured results.
- **Known limitations:** All decisions are PROPOSED pending approval; IAM/EMNIST data remain absent; vocabulary must be derived from licensed IAM transcripts; no performance figures are claimed.
- **Remaining issues:** See M0 audit §9 risks and the deferred-capability register in `docs/DECISIONS.md` (D-21).
- **Next action:** Await owner approval; do not start M2 automatically.

---

## M2 Verification Summary

- **Objective completed:** Working Python environment, pinned/split dependencies, YAML configuration with env overrides, package initialization, logging, pytest/Ruff configuration, updated `.gitignore`, and environment smoke tests.
- **Files created:** `configs/default.yaml`, `pyproject.toml`, `handwriting-recognition/requirements-dev.txt`, `handwriting-recognition/requirements-optional.txt`, `handwriting-recognition/config/{__init__.py,loader.py}`, `handwriting-recognition/utils/{__init__.py,logging_config.py}`, `handwriting-recognition/tests/{__init__.py,test_environment.py}`, package `__init__.py` files for `api`, `backend`, `dataset`, `models`, `preprocessing`, and `docs/ENVIRONMENT_SETUP.md`.
- **Files modified:** `handwriting-recognition/requirements.txt`, `.gitignore`, `docs/PROJECT_STATUS.md`.
- **Environment decision:** Python 3.11 absent; used available Python 3.13.2 in a new root `.venv`. PyTorch 2.15.0 cp313 Windows wheel verified. Broken legacy `handwriting-recognition/venv` left untouched and ignored.
- **Commands/results:** `pip install` succeeded; `pip check` → no broken requirements; `pytest --collect-only` → 7 collected; first `pytest -q` → 3 passed / 4 failed (config validation bug); bug fixed; final `pytest -q` → **7 passed in 2.43s**.
- **Actual verification:** torch 2.15.0+cpu, numpy 2.3.3, cv2 5.1.0, Pillow 13.0.0; `cuda_available False` — no GPU claim.
- **Known limitations:** Python 3.11 unavailable; no dataset/model implementation; no CPU performance benchmark; optional dependencies not installed.
- **Remaining issues:** M0/M1 risks still open; IAM/EMNIST data absent; Milestone 3 blocked until M2 approval.
- **Next action:** Await owner approval before starting Milestone 3.

---

## M3 Verification Summary

- **Objective completed:** MNIST IDX loading/validation, IAM annotation parsing with official-partition enforcement, validation reporting, deterministic manifests, and a data quality report. No dataset download, no model training.
- **Files created:** `handwriting-recognition/dataset/{idx.py,iam.py,manifest.py,pipeline.py}`, `scripts/build_data_manifests.py`, `handwriting-recognition/tests/{test_mnist.py,test_iam.py}`, `docs/IAM_ACQUISITION.md`, `reports/data_quality_report.md`, `reports/manifests/*.jsonl`.
- **Files modified:** `configs/default.yaml` (dataset section), `handwriting-recognition/config/loader.py` (new required section), `.gitignore` unchanged this milestone, `docs/PROJECT_STATUS.md`.
- **Real MNIST results:** train 60,000 images/labels; test 10,000 images/labels; 28x28 unsigned-byte; labels 0–9 with real histograms; magic/size/count/range checks PASS; split files distinct by SHA-256.
- **IAM status:** BLOCKED — `lines.txt` and split files absent; official host verification timed out. Empty blocked manifests generated; no statistics fabricated. Parser and writer-disjointness checks verified with synthetic fixtures.
- **Commands/results:** `pytest -q` → 15 passed; first pipeline run produced 5 manifests + report; second run produced byte-identical outputs (all 6 files reproducible).
- **Bugs found and fixed during testing:** truncated IDX file raised uncaught memmap error — loader now guards memmapping; synthetic fixtures corrected (distinct images, valid size assertion).
- **Known limitations:** real IAM split integrity cannot be confirmed until licensed data is supplied; duplicate detection is exact-byte SHA-256 only; no model or accuracy work performed.
- **Remaining issues:** Owner must complete `docs/IAM_ACQUISITION.md` checklist; EMNIST remains optional and absent.
- **Next action:** Await owner approval; do not start model training without a new milestone prompt.

---

## M4 Verification Summary

- **Objective completed:** Implemented the shared preprocessing pipeline and the device-aware CNN + BiLSTM + CTC model architecture. No training loop, API, frontend, dataset download, or model checkpoint was introduced.
- **Files created:** `handwriting-recognition/preprocessing/preprocess.py`, `handwriting-recognition/models/{cnn_model.py,crnn_ctc_model.py,decoding.py}`, `handwriting-recognition/tests/{test_preprocessing.py,test_models.py}`.
- **Files modified:** `configs/default.yaml` (model vocabulary, blank token, CNN/LSTM settings), `handwriting-recognition/config/loader.py` (model config validation), `docs/PROJECT_STATUS.md`; manifests/report regenerated with the new config hash.
- **Commands/results:** `pytest -q` → **22 passed**. First runs exposed real config issues (unquoted YAML digits parsed as integers; one incorrect test shape assertion) — all corrected without weakening checks.
- **Verified behaviour:** deterministic grayscale/denoise/binarize/deskew/normalize/resize; aspect-ratio-preserving height normalization with configurable width cap; padded batches with true lengths; CRNN forward on variable widths with packed BiLSTM; log-probability outputs summing to 1; greedy CTC blank/repeat collapse; CPU-only execution.
- **Known limitations:** No trained weights, no accuracy figures, no CUDA claim (`cuda_available False` from M2); case-folded uppercase vocabulary is provisional per D-04 until licensed IAM transcripts are available; augmentation remains deferred to the training milestone.
- **Remaining issues:** IAM acquisition still BLOCKED; training/evaluation/inference/API/frontend still unimplemented.
- **Next action:** Await owner approval before starting training/inference work.

---

## M4B Verification Summary

- **Objective completed:** EDA from validated data, generated figures, independent MNIST/IAM preprocessing adapters, controlled training-only augmentation, and automated tests.
- **Files created:** `scripts/run_eda.py`, `handwriting-recognition/preprocessing/{mnist.py,iam.py}`, `handwriting-recognition/tests/test_preprocessing_pipelines.py`, `reports/data_analysis_report.md`, `reports/figures/*.png`.
- **Files modified:** `configs/default.yaml` (augmentation + foreground policy + figure/report paths), `handwriting-recognition/config/loader.py` (new config validation), `handwriting-recognition/requirements-dev.txt` (matplotlib), `handwriting-recognition/preprocessing/augment.py` (implemented), `docs/ENVIRONMENT_SETUP.md`, `docs/PROJECT_STATUS.md`.
- **Real EDA results:** MNIST 60,000 train / 10,000 test, all 28x28 grayscale, pixel range 0..255, mean 33.318, integrity PASS, exact class histogram recorded. Five figures generated from real samples (class distribution, pixel intensity, dimensions, seeded sample grid, lowest-contrast samples).
- **IAM status:** BLOCKED — annotation/split files absent; no IAM figures or statistics fabricated.
- **Commands/results:** `pip install -r requirements-dev.txt` → matplotlib installed, `pip check` clean; `pytest -q` → **27 passed**; `python scripts/run_eda.py` → report + 5 figures.
- **Engineering decisions:** MNIST normalization preserves labels; IAM grayscale + foreground polarity normalization + aspect-ratio-preserving resize + padding; augmentation is seeded, mild, config-driven and called only from training; preprocessing output is independent of augmentation config.
- **Known limitations:** IAM EDA impossible until licensed data supplied; augmentation has no training-loop integration yet; no accuracy or performance claims.
- **Remaining issues:** IAM acquisition BLOCKED; training/evaluation/inference/API/frontend not yet implemented.
- **Next action:** Await owner approval.

---

## M5 Verification Summary

- **Objective completed:** Trained a compact CNN on MNIST, checkpointed it, evaluated on the untouched test split, and analyzed real misclassifications. Explicitly documented that this is not line recognition.
- **Files created:** `handwriting-recognition/models/digit_cnn.py`, `handwriting-recognition/training/{__init__.py,mnist_digit.py}`, `handwriting-recognition/evaluation/{__init__.py,metrics.py,evaluate_digit.py}`, `handwriting-recognition/tests/test_digit_cnn.py`, `reports/digit_evaluation.md`, `reports/digit_error_analysis.md`, `reports/figures/mnist_digit_errors.png`, `docs/MNIST_DIGIT_BASELINE.md`.
- **Files modified:** `configs/default.yaml` (digit training settings and report paths), `handwriting-recognition/config/loader.py`, `docs/PROJECT_STATUS.md`; manifests regenerated after config change.
- **Training:** 3 epochs, batch 64, Adam lr 0.001, seeded 55,000/5,000 train/validation split, CPU. Best validation accuracy 0.9878.
- **Test results (actual):** accuracy 0.9884; macro precision/recall/F1 0.9884; 116/10,000 misclassified; class-wise metrics and confusion matrix in `reports/digit_evaluation.md`.
- **Checkpoint:** `models/saved/digit_cnn.pt` (gitignored) stores state dict, model config, class mapping, metadata and versions; reload verified by test.
- **Bugs fixed during testing:** `torch.__version__` stored as a non-primitive `TorchVersion` object broke `weights_only=True` loading; now stored as `str`.
- **Known limitations:** CPU-only; no line-recognition claim; no IAM data; checkpoint excluded from git by design.
- **Next action:** Await owner approval before further milestones.

---

## M6 Verification Summary

- **Objective completed:** Implemented vocabulary handling, CRNN-CTC training with explicit CTC validation, custom collate, resumable checkpointing, greedy decoding and measured CPU training logs.
- **Files created:** `handwriting-recognition/models/vocab.py`, `handwriting-recognition/dataset/iam_dataset.py`, `handwriting-recognition/training/{ctc_collate.py,line_ctc.py}`, `handwriting-recognition/evaluation/ctc_metrics.py`, `handwriting-recognition/tests/{ctc_fixture.py,test_line_ctc.py}`, `scripts/run_synthetic_line_training.py`, `docs/CTC_VOCABULARY.md`, `reports/synthetic_line_training.md`.
- **Files modified:** `configs/default.yaml` (unknown token, line training settings), `handwriting-recognition/config/loader.py`, `docs/PROJECT_STATUS.md`; manifests regenerated after config change.
- **IAM status:** BLOCKED — only empty `forms/` and `lines/` folders; no annotations or split files. No IAM training or metrics were fabricated.
- **Synthetic validation run:** 8 train / 8 val generated line images, 2 epochs, batch 4, CPU, 24,539 parameters, best CER 0.9583 (meaningless pipeline check), epoch durations ~0.2 s, throughput 43–48 images/s, peak Python tracemalloc 0.3–0.4 MB.
- **Bugs fixed during testing:** CTCLoss in PyTorch 2.15 requires `(T,B,C)` (no `batch_first`); checkpoint path now uses configured `paths.model_dir`; synthetic fixture folder layout corrected.
- **Tests:** 35 passed. CTC infeasible alignments, unknown characters, target lengths, shapes and blank index are explicitly validated.
- **Known limitations:** No real IAM data; no accuracy claim; `tracemalloc` is not total RSS; full IAM CPU training speed is not promised.
- **Next action:** Await owner approval. Real training requires completing `docs/IAM_ACQUISITION.md`.

---

## M7 Verification Summary

- **Objective completed:** Implemented CER/WER/exact-line evaluation, operation-level error analysis, controlled model comparison, experiment records and final model selection on the HF IAM-line mirror.
- **Files created:** `dataset/hf_iam_dataset.py`, `evaluation/evaluate_hf_line.py`, `scripts/run_ctc_experiments.py`, `handwriting-recognition/tests/test_ctc_metrics.py`, `reports/ctc_experiments.md`, `reports/ctc_model_comparison.md`, `reports/ctc_final_evaluation.md`, `reports/ctc_error_analysis.md`, `reports/figures/ctc_error_examples.png`, `docs/CTC_EVALUATION.md`.
- **Files modified:** `configs/default.yaml` (HF source, subsets, height 48, width cap 2560, report path), `config/loader.py` unchanged this milestone, `evaluation/ctc_metrics.py`, `training/line_ctc.py`, `tests/test_line_ctc.py`, `docs/HF_IAM_LINE_DATASET.md`, `docs/PROJECT_STATUS.md`; data manifests regenerated.
- **Real results:** baseline val CER 1.0000; improved val CER 0.9897; selected improved by validation CER; final test CER 0.9890, WER 0.9999, exact match 0.0000 on 2,915 lines; 1,161 substitutions / 123,071 deletions / 0 insertions.
- **Interpretation:** model is effectively untrained after one epoch on 1,000 samples; no meaningful recognition improvement is claimed. Error analysis documents under-training rather than spacing/punctuation failures.
- **Writer split:** exact image-hash overlap across declared splits is zero, but **writer-independent evaluation is NOT verifiable** because the mirror has no writer IDs.
- **Tests:** 37 passed after adding CTC metric tests.
- **Next action:** Await owner approval. Official IAM with writer IDs is required to satisfy writer-independence acceptance.

---

## M8 Verification Summary

- **Objective completed:** Built a standalone inference package with safe checkpoint loading, input validation, cached engine, deterministic greedy decoding, structured responses and measured timings.
- **Files created:** `inference/{__init__.py,errors.py,validation.py,checkpoint.py,engine.py}`, `scripts/benchmark_inference.py`, `tests/test_inference.py`, `docs/INFERENCE.md`, `reports/inference_benchmark.md`.
- **Files modified:** `configs/default.yaml` (inference settings and report path), `config/loader.py`, `docs/PROJECT_STATUS.md`; manifests regenerated after config change.
- **Safety:** `weights_only=True`, architecture/vocabulary/parameter-count checks, CPU-only device selection, no `training.*` imports in inference.
- **Real benchmark:** model loading 86.2 ms, preprocessing 2.7 ms, inference 10.1 ms, total 12.9 ms mean over 5 calls on an 800×128 grayscale PNG.
- **Bug fixed during testing:** older checkpoints lack the new `inference` config section; input validation now uses the live config while preprocessing uses the checkpoint config.
- **Tests:** 41 passed.
- **Known limitations:** selected checkpoint is effectively untrained; writer independence still unverifiable; no GPU claim.
- **Next action:** Await owner approval.

---

## M9 Verification Summary

- **Objective completed:** Integrated the standalone inference engine with FastAPI using separated routes, schemas, service, config and logging layers.
- **Files created:** `api/{schemas.py,errors.py}`, `backend/inference.py` (implemented), `backend/app.py` (implemented), `api/routes.py` (implemented), `tests/test_api.py`, `docs/API.md`.
- **Files modified:** `inference/checkpoint.py` and `inference/engine.py` (expose safe checkpoint metadata for `/model-info`), `docs/PROJECT_STATUS.md`.
- **Endpoints:** `GET /health`, `GET /model-info`, `POST /predict`, plus FastAPI OpenAPI docs.
- **Security:** configured upload size limit, declared MIME + actual decoded image validation, in-memory processing (no temp files), CORS from config, generic error messages and structured error envelopes; no authentication added.
- **Real server check:** uvicorn smoke test on port 8765 returned health `ok`, `model_ready=true`, model_id `ac58f9ce999b`, architecture `cnn_bilstm_ctc`, and OpenAPI paths `/health`, `/model-info`, `/predict`.
- **Tests:** 50 passed, including mocked endpoint tests, oversized/invalid upload tests, inference-failure tests, OpenAPI schema test, real-checkpoint integration test, and a subprocess test proving no `training.*` modules import at startup.
- **Known limitations:** current checkpoint is effectively untrained; no confidence score exposed; writer independence remains unverifiable for HF mirror.
- **Next action:** Await owner approval.

---

## M10 Verification Summary

- **Objective completed:** Built a React 19 + Vite frontend with upload, drag-and-drop, preview, validation, recognition, editable output, copy/download/clear, accessible controls and responsive layout.
- **Files created:** `frontend/package.json`, `package-lock.json`, `vite.config.js`, `index.html`, `src/{main.jsx,App.jsx,styles.css,App.test.jsx}`, `src/components/{Header,Hero,Uploader,OutputPanel,Footer}.jsx`, `src/lib/{api.js,format.js}`, `docs/FRONTEND.md`.
- **Files modified:** `.gitignore`, `configs/default.yaml` (frontend dist path), `api/routes.py` + `api/schemas.py` (`GET /config`), `backend/app.py` (static serving), `tests/test_api.py`, `docs/DECISIONS.md` (D-22), `docs/ARCHITECTURE.md`, `docs/PROJECT_STATUS.md`.
- **Decision:** React adopted per explicit owner instruction; D-12 superseded for UI. No fake prediction data is ever rendered.
- **Real verification:** `npm test` → 10 passed; `npm run build` → successful; real uvicorn root `/` → HTTP 200 with Pen2Pixel title, `/health` ok, `/config` max_bytes 10,485,760; Python suite → 52 passed.
- **Known limitations:** selected CTC checkpoint is effectively untrained; writer independence remains unverifiable for HF mirror; Node/npm required for frontend development.
- **Next action:** Await owner approval.

---

## M11 Verification Summary

- **Objective completed:** Full technical validation including real frontend→API→model E2E, unit/edge-case tests, performance measurements, security review and code review.
- **Files created:** `tests/test_edge_cases.py`, `frontend/src/App.integration.test.jsx`, `scripts/qa_performance.py`, `reports/qa_performance.md`, `reports/FINAL_QA_REPORT.md`, `reports/fixtures/real_iam_line.png` (gitignored).
- **Files modified:** `frontend/src/lib/api.js` (configurable API base), `frontend/package.json` (undici for E2E), `.gitignore` (QA fixtures), `dataset/iam.py`, `training/mnist_digit.py`, `tests/test_line_ctc.py` (unused imports removed), `docs/PROJECT_STATUS.md`.
- **Tests:** 59 Python passed; 10 UI unit + 1 E2E passed; npm audit 0 vulnerabilities; pip check clean; build successful.
- **Real E2E:** jsdom React UI posted a real IAM line image to live uvicorn and rendered genuine model output in the editable textarea.
- **Performance:** model init 21.0 ms; direct inference 45.8 ms; API response 222.3 ms; peak Python tracemalloc 7.71 MB (not RSS).
- **Bugs fixed:** jsdom/undici multipart mismatch in E2E harness; three unused imports; E2E test now skipped unless API base URL is set.
- **Production readiness:** **NO**. Blockers: effectively untrained CTC model, unverifiable writer independence, unresolved HF/IAM licensing conflict.
- **Next action:** Await owner approval; resolve model/data blockers before production claims.

---

## M12 Verification Summary

- **Objective completed:** Added model artifact registry and verifier, deployment/reproducibility documentation, CI workflow, environment example, and a professional root README with real results only.
- **Files created:** `model_registry.json`, `scripts/verify_model_artifact.py`, `docs/MODEL_ARTIFACTS.md`, `docs/DEPLOYMENT.md`, `docs/REPRODUCIBILITY.md`, `.env.example`, `.github/workflows/ci.yml`.
- **Files modified:** root `README.md` (full rewrite), `pyproject.toml` (markers + correctness-focused Ruff rules), `requirements-dev.txt` (ruff), `dataset/iam.py`, `training/mnist_digit.py`, `tests/test_mnist.py`, `tests/test_preprocessing_pipelines.py`, `tests/test_api.py`, `frontend/package.json`, `frontend/package-lock.json`, `docs/PROJECT_STATUS.md`.
- **Artifact verification:** SHA-256, size, architecture, vocabulary and parameter-count checks PASS for `ctc_improved`, `ctc_baseline` and `digit_cnn`.
- **Clean environment:** fresh venv + pinned requirements → Python 3.13.2, `pip check` clean, Ruff clean, imports OK, 54 dataset/checkpoint-independent tests passed.
- **Frontend:** `npm ci`, `npm test` (10 passed, 1 gated), `npm run build`, and real E2E with live API all passed. jsdom 31 requires Node ≥24.15 and warns on Node 24.11; non-fatal and CI uses Node 24.x.
- **Documentation honesty:** README states the CTC model is untrained, writer independence is unverifiable, HF licensing is unresolved, and no browser screenshots exist — only real generated figures.
- **Next action:** Await owner approval; production blockers unchanged.

---

## Post-review model update (2026-12-28)

- Wired training-only augmentation into `collate_ctc` and added explicit CTC feasibility filtering/reporting in `training/line_ctc.py`.
- Trained `ctc_demo.pt` for 3 epochs on 4,000 HF train lines (height 32, lr 0.002, augmentation enabled, 1 infeasible train sample excluded): validation CER **0.5232**.
- Full HF test evaluation: CER **0.5744**, WER **0.9309**, exact match **0.0000** on 2,912 evaluated lines (3 infeasible excluded); genuine non-empty predictions on all 12 checked samples.
- Switched `inference.checkpoint_name` to `ctc_demo.pt`; updated `model_registry.json` (verification PASS), README, artifact/deployment/reproducibility docs.
- Still not production quality and writer independence remains unverifiable.

---

## Change Log

| Date | Change |
|---|---|
| 2026-11-25 | Initial status file created for Milestone 0 audit. |
| 2026-11-25 | Milestone 1 requirements and architecture documentation added; M1 marked COMPLETED pending approval. |
| 2026-11-25 | Milestone 2 environment and foundation implemented; 7 smoke tests passing; M2 marked COMPLETED pending approval. |
| 2026-11-25 | Milestone 3 dataset pipeline implemented; 15 tests passing; deterministic manifests and data quality report generated; IAM acquisition blocked pending owner. |
| 2026-11-25 | Owner approved Milestone 3; IAM acquisition remains BLOCKED; awaiting next milestone prompt. |
| 2026-11-25 | Milestone 4 preprocessing and CRNN-CTC architecture implemented; 22 tests passing; pending approval. |
| 2026-12-06 | EDA and image-preprocessing milestone implemented; 27 tests passing; 5 real MNIST figures generated; IAM EDA blocked; pending approval. |
| 2026-12-06 | MNIST digit CNN trained and evaluated (accuracy 0.9884); 31 tests passing; pending approval. |
| 2026-12-06 | CNN-BiLSTM-CTC line pipeline implemented and synthetically validated; 35 tests passing; real IAM training blocked. |
| 2026-12-06 | Teklia IAM-line (Hugging Face) dataset downloaded and verified: declared splits match, zero image-hash overlap; writer-level integrity not verifiable; width cap issue documented. |
| 2026-12-06 | Milestone 7 evaluation and controlled comparison completed; CER 0.9890/WER 0.9999 on genuine test predictions; writer-independence blocked; pending approval. |
| 2026-12-07 | Milestone 8 reusable inference engine implemented; 41 tests passing; CPU timings measured; pending approval. |
| 2026-12-07 | Milestone 9 FastAPI backend implemented; 50 tests passing; real uvicorn startup verified; pending approval. |
| 2026-12-07 | Milestone 10 React frontend implemented and served by FastAPI; 10 UI + 52 API/ML tests passing; pending approval. |
| 2026-12-07 | Milestone 11 QA completed: 59 Python + 10 UI + 1 real E2E tests passing; report generated; system not production-ready. |
| 2026-12-07 | Milestone 12 deployment/MLOps documentation and CI added; clean-environment verification passed; artifact verifier PASS. |
| 2026-12-14 | Milestone 13 final engineering review delivered; mock interview started; project not complete due model/evaluation blockers. |
| 2026-12-28 | Wired training-only augmentation and CTC feasibility checks; trained `ctc_demo.pt` (CER 0.5744, WER 0.9309); switched default API checkpoint. |
