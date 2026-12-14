# Pen2Pixel — Final Engineering Review & Interview Preparation

**Date:** 2026-12-14
**Reviewer role:** Principal Engineer / Senior ML Engineer / System Design Interviewer
**Repository state:** clean at `b9d2ae2`; 59 Python tests collected; 10 UI tests + 1 real E2E test previously passed.
**Overall verdict:** the **engineering stack is complete**, but the **project is not complete** under the stated final acceptance criteria because the CTC model is effectively untrained and writer-independent evaluation cannot be verified with the current dataset. No production or accuracy claim is supported.

---

# PART A — ENGINEERING AUDIT

## A1. Software engineering

| Area | Assessment | Evidence |
|---|---|---|
| Code structure | Strong separation: `dataset/`, `preprocessing/`, `models/`, `training/`, `evaluation/`, `inference/`, `backend/`, `api/`, `frontend/`. Inference has no `training.*` imports (verified by subprocess test). | `docs/ARCHITECTURE.md`, `tests/test_api.py::test_api_startup_does_not_import_training` |
| Modularity | API route handlers contain no model/preprocessing logic; `backend/inference.py` owns model lifecycle; `inference/` owns prediction. | `api/routes.py`, `backend/app.py`, `backend/inference.py` |
| Maintainability | Config-driven paths/limits/hyperparameters; typed errors; deterministic manifests; documented decisions. Remaining style lint is deferred. | `configs/default.yaml`, `pyproject.toml`, `docs/DECISIONS.md` |
| Error handling | Typed `ApiError`, `ImageValidationError`, `CheckpointError`, `VocabularyMismatchError`, `InferenceError`; generic public messages; structured error envelope. | `api/errors.py`, `inference/errors.py`, `api/routes.py` |
| Type safety | Most new modules use type hints; Pydantic validates API schemas. Full static type checking is not configured. | `api/schemas.py`, module signatures |
| Configuration | Single YAML source of truth plus `PEN2PIXEL__SECTION__KEY` overrides; no secrets or machine-specific absolute paths committed. | `configs/default.yaml`, `.env.example`, `config/loader.py` |
| Logging | Central `configure_logging`; API logs request IDs and timings; no image/text content logged by default. | `utils/logging_config.py`, `api/routes.py` |

## A2. Data engineering

- **Quality:** MNIST integrity verified (magic numbers, exact sizes, counts, label range, split separation). HF IAM-line mirror splits match declared counts (6,482/976/2,915), zero decode failures, zero empty transcriptions. Evidence: `reports/data_quality_report.md`, `reports/iam_hf_data_quality_report.md`.
- **Reproducibility:** deterministic JSONL manifests with config hashes; pipeline reruns byte-identical. Evidence: Milestone 3 verification.
- **Writer independence:** **not verified**. HF mirror contains only `image` + `text`; no writer IDs. Exact image-hash overlap is zero, which is not a writer-level guarantee. Evidence: `docs/HF_IAM_LINE_DATASET.md`, `reports/iam_hf_data_quality_report.md`.
- **Leakage prevention:** official splits used as declared; no test data used for training decisions; train/val/test image-hash overlap zero. Writer-level leakage cannot be excluded.
- **Preprocessing correctness:** one shared preprocessing implementation; checkpoint config used for inference preprocessing; aspect ratio preserved; padding masks and true lengths fed to CTC. Evidence: `preprocessing/preprocess.py`, `training/ctc_collate.py`, tests.

## A3. Machine learning

- **Architecture:** compact CNN (1→16→32 channels in experiments) → BiLSTM → projection to 42 chars + blank. Reasonable baseline; no evidence of convergence. Evidence: `models/crnn_ctc_model.py`, `models/cnn_model.py`.
- **Training pipeline:** seeded, CPU-first, resumable checkpoints, gradient clipping, early stopping, validation CER. Evidence: `training/line_ctc.py`.
- **Loss:** `nn.CTCLoss` called with `(T,B,C)` logits and downsampled input lengths; infeasible alignments raise explicit errors. Evidence: `training/line_ctc.py`, `training/ctc_collate.py`.
- **Decoding:** greedy best-path with blank removal and repeat collapse; no beam search. Evidence: `models/decoding.py`.
- **Evaluation correctness:** CER/WER/edit operations implemented with edit distance and tested on known examples; metrics come from genuine predictions. Evidence: `evaluation/ctc_metrics.py`, `tests/test_ctc_metrics.py`.
- **Generalization:** not demonstrated. One epoch on 1,000 training samples produced CER 0.9890, WER 0.9999, exact match 0.0000 on 2,915 test lines. Evidence: `reports/ctc_final_evaluation.md`.
- **Error analysis:** dominated by deletions (123,071) and zero insertions — consistent with under-training, not subtle recognition failure. Evidence: `reports/ctc_error_analysis.md`.
- **Augmentation:** implemented and tested but **not wired into the CTC training loop**; config `augmentation.enabled: false`. Evidence: grep shows `augment_training_image` used only in `preprocessing/augment.py` and tests.

## A4. Backend

- API design: `/health`, `/model-info`, `/config`, `/predict`, OpenAPI; consistent success/error JSON. Evidence: `api/routes.py`, `api/schemas.py`.
- Validation: size from config, declared MIME plus decoded image validation, dimensions and blank detection; server authoritative. Evidence: `inference/validation.py`, `api/routes.py`.
- Model loading: cached engine, `weights_only=True`, architecture/vocab/parameter checks; missing checkpoint → 503. Evidence: `inference/checkpoint.py`, `inference/engine.py`.
- Response contracts: Pydantic models; no confidence score (not meaningful). Evidence: `api/schemas.py`.
- Reliability: request IDs, generic errors, no temp files; real uvicorn smoke passed. Evidence: `docs/API.md`, QA report.

## A5. Frontend

- Usability: upload → preview → recognize → editable text → copy/download/clear; no fake predictions. Evidence: `frontend/src/App.jsx`, `docs/FRONTEND.md`.
- Accessibility: semantic sections, labels, `role="alert"`, keyboard-operable controls, focus styles. Evidence: `frontend/src/styles.css`, `frontend/src/components/*`.
- Responsiveness: single-column mobile layout at 760px; test asserts the media rule. Evidence: `App.test.jsx`.
- Error states: invalid file, API failure, backend unavailable, empty result all tested. Evidence: `tests/test_api.py` and Vitest suite.
- Integration: real E2E with actual IAM image passed using undici fetch/FormData in jsdom. Evidence: `App.integration.test.jsx`.

## A6. MLOps

- Artifact management: `model_registry.json` with checksums and metadata; verifier passes for all three local checkpoints; checkpoints gitignored. Evidence: `scripts/verify_model_artifact.py`.
- Reproducibility: exact Python/Node/package versions, seeds, commands and dataset acquisition documented. Evidence: `docs/REPRODUCIBILITY.md`.
- Dependencies: pinned Python and npm lockfile; `pip check` clean, `npm audit` 0 vulnerabilities. `pip-audit` unavailable. Evidence: `requirements*.txt`, `package-lock.json`, QA report.
- Deployment: FastAPI + Uvicorn + backend-served React build; clean-env verification passed; no Docker/K8s/cloud. Evidence: `docs/DEPLOYMENT.md`.
- Monitoring: logs and measured timings exist; no metrics endpoint, alerting, or drift monitoring. Evidence: current API surface.

## A7. Security

- Upload validation: size/MIME/decoded image/dimensions enforced; no client-controlled filesystem paths. Evidence: `api/routes.py`, `inference/validation.py`.
- File handling: uploads processed in memory; no temp files. Evidence: QA grep and route implementation.
- Dependency risks: `npm audit` 0; Python CVE scan unavailable; `pip check` clean. Evidence: `reports/FINAL_QA_REPORT.md`.
- Checkpoint safety: `torch.load(..., weights_only=True)` plus schema validation. Evidence: `inference/checkpoint.py`.
- CORS empty by default; no secrets committed; no auth (accepted for research prototype). Evidence: `configs/default.yaml`, `.env.example`, `docs/API.md`.

---

# PART B — PRIORITIZED IMPROVEMENTS

| ID | Priority | Problem | Evidence | Impact | Recommended fix | Est. effort |
|---|---|---|---|---|---|---|
| B1 | **P0** | CTC model is effectively untrained | CER 0.9890, WER 0.9999, exact match 0.0000; 1161 substitutions / 123,071 deletions | No useful recognition; no accuracy claim possible | Obtain licensed IAM, train full split for multiple epochs with controlled HPO; re-evaluate on untouched writer-independent test | High (multi-day CPU; dataset-dependent) |
| B2 | **P0** | Writer-independent split integrity unverifiable | HF mirror has only `image` + `text`; no writer IDs | Generalization metrics cannot be trusted | Acquire official IAM with `writers.txt` and verify writer-disjoint train/val/test | Medium–High (license + setup) |
| B3 | **P0** | Dataset licence conflict unresolved | HF card says MIT; original IAM is non-commercial research only | Legal/compliance risk if reused or distributed | Confirm applicable terms with owner; prefer official licensed IAM; record attribution | Low–Medium (decision + documentation) |
| B4 | P1 | Augmentation implemented but unused in training | `augment_training_image` referenced only by `augment.py` and tests; `augmentation.enabled: false` | Missing robustness gains; config exists but has no effect on training | Wire seeded training-only augmentation into `IamLineDataset`/collate path; keep validation/test unaugmented | Medium (~0.5–1 day) |
| B5 | P1 | CI excludes all dataset/model-dependent tests | `ci.yml` runs `-m "not dataset and not integration"`; 5 tests deselected locally | ML correctness regressions can pass CI | Add scheduled/manual CI job with cached fixtures or small tracked synthetic fixtures; never download full IAM in PR CI | Medium (~1 day) |
| B6 | P1 | Tiny training subset and one epoch | 1,000 train samples, 1 epoch in `reports/ctc_experiments.md` | Severe underfit; comparison not representative | Run longer controlled experiments on full official split; track all configs | High |
| B7 | P1 | No model artifact distribution strategy | Checkpoints gitignored; registry only records local hashes | Fresh deployment cannot serve predictions until local training | Define approved artifact store/handoff and document retrieval; keep large files out of Git | Low–Medium |
| B8 | P1 | No operational monitoring beyond logs | API exposes timings but no metrics/alerting endpoint | Failures or drift would not be observable | Add request counters, error rates, latency histograms and health/degraded diagnostics; no dataset content in logs | Medium |
| B9 | P2 | Python CVE scanning unavailable | `pip-audit` not installed (`reports/FINAL_QA_REPORT.md`) | Dependency risk not fully assessed | Add `pip-audit` to CI dev tooling and run it | Low |
| B10 | P2 | Full style lint deferred | `pyproject.toml` selects only `E9,F63,F7,F82` | Formatting/import style may drift | Incrementally fix E/F/I findings and enable broader Ruff rules | Medium |
| B11 | P2 | No authentication on API | `docs/API.md` states none added | Public exposure would be unrestricted | Add auth only when product requirements justify it; keep research default | Medium |
| B12 | P2 | No real browser screenshots | README uses generated data figures only | Weaker visual documentation | Add browser-based screenshot capture after UI stabilises; no fabricated images | Low |
| B13 | P3 | Optional unused dependencies | `pandas`, `scikit-learn` have no imports; `torchvision` only in optional EMNIST script | Slightly larger optional install surface | Remove or clearly gate with documented purpose | Low |
| B14 | P3 | jsdom engine warning on Node 24.11 | npm warns jsdom 31 requires Node ≥24.15; tests still pass | Noisy local installs | Pin Node ≥24.15 in developer docs; CI already uses Node 24.x | Low |

---

# PART C — PROJECT DEFENSE QUESTIONS

1. How did you formulate the problem, and why is a text-line image the right first scope?
2. Why does handwriting recognition require sequence modeling rather than independent character classification?
3. Why is MNIST alone insufficient for Pen2Pixel?
4. Why was IAM selected as the primary dataset, and what role does the HF mirror play?
5. Why does writer-independent splitting matter, and how would you verify it with official IAM?
6. What does the CNN feature extractor do, and why collapse image height?
7. Why use a Bidirectional LSTM after CNN features?
8. How does CTC loss align variable-length inputs and transcriptions without explicit alignment labels?
9. Explain greedy CTC decoding: blank handling and repeated-character collapse.
10. How do you handle variable-width images and padding without corrupting CTC lengths?
11. Define CER and WER and explain when each is misleading.
12. What evidence of overfitting or underfitting did you observe, and what would you change?
13. Which augmentations are appropriate for handwriting, and how do you ensure they do not change the transcription?
14. Walk through inference from uploaded bytes to JSON response.
15. Why did you separate FastAPI routes, schemas, service and inference engine?
16. What validations does `/predict` perform, and which errors map to which HTTP codes?
17. How does the React frontend stay consistent with the backend contract?
18. What CPU constraints affected training, and what design choices kept the pipeline device-aware?
19. Describe the deployment architecture and why Docker/Kubernetes were not added.
20. What trade-offs did you make between scope, correctness, reproducibility and sophistication?

---

# PART D — MOCK INTERVIEW (INTERACTIVE)

Rules for this section:

- I will ask **one question at a time**.
- You answer first.
- I will then evaluate correctness, identify gaps, explain the correct reasoning, provide an improved interview-quality answer, and ask a deeper follow-up.
- No answers are provided before your attempt.

**Question 1 (Problem formulation):**

> You are asked to build Pen2Pixel. State the problem precisely, define the primary task and the output contract, explain why you chose text-line recognition as the first milestone, and identify one thing that is explicitly out of scope.

**Please answer this question before I continue.**

---

# PART E — FINAL PROJECT SUMMARY

## GitHub project description

Pen2Pixel is a modular handwriting text-line recognition prototype. It provides a React interface, a FastAPI inference API, a PyTorch CNN-BiLSTM-CTC model with CTC decoding, reproducible dataset manifests, a safe cached inference engine, and documented deployment/CI workflows. The repository emphasizes transparency: current model metrics are reported honestly, dataset licensing conflicts are disclosed, and writer-independent evaluation is explicitly marked as unverified.

## Resume-ready bullets

- Built a modular Pen2Pixel handwriting-recognition stack spanning PyTorch training, FastAPI inference, React UI, pytest/Vitest suites and GitHub Actions CI.
- Implemented a device-aware CNN-BiLSTM-CTC model with explicit CTC input/target length validation, greedy decoding and resumable checkpointing.
- Created deterministic MNIST and IAM-line manifests with integrity checks; verified zero exact image-hash overlap across declared IAM mirror splits.
- Integrated a cached, `weights_only=True` inference engine with typed validation and structured API error contracts.
- Measured real CPU performance: 21.0 ms model init, 45.8 ms direct inference, 222.3 ms API response on one IAM line image.
- Documented artifact checksums, licensing caveats, deployment steps and QA findings; explicitly disclosed that the CTC model is untrained (CER 0.9890, WER 0.9999).

## Technical project explanation

The app accepts one handwritten English line image. FastAPI validates the upload, the inference engine preprocesses it consistently with training, the CRNN produces log probabilities over vocabulary plus a CTC blank, greedy decoding converts frames to text, and the React UI renders the genuine result in an editable textarea. Training and inference are separate; the API never imports training code.

## Architecture explanation

Offline: dataset tools → shared preprocessing → model/training → checkpoints → evaluation. Online: React → FastAPI routes → inference service → cached engine → preprocessing/model/decoder → JSON. Configuration lives in one YAML file with environment overrides; checkpoints carry their own preprocessing config to prevent train/serve skew.

## Actual model evaluation summary

- MNIST digit CNN: accuracy **0.9884**, macro F1 **0.9884** on 10,000 untouched test images.
- CTC line model (HF test): CER **0.9890**, WER **0.9999**, exact match **0.0000** on 2,915 lines. The model is effectively untrained; no recognition performance claim is made.

## Limitations

Untrained CTC checkpoint; no writer IDs in the available mirror; unresolved licence conflict; CPU-only; no browser screenshots; no auth; no drift monitoring; full style lint deferred.

## Future scope

Acquire licensed official IAM with writer IDs, train a converged model with controlled HPO, wire training-only augmentation, add beam search and language-model rescoring, add monitored deployments and authenticated access if justified, and capture real UI screenshots.

---

# FINAL ACCEPTANCE STATUS

| Criterion | Status |
|---|---|
| Recognition workflow works (engineering flow) | PASS |
| Model evaluation is valid and supports a quality claim | **FAIL** — metrics are correctly computed but model is untrained and writer independence is unverifiable |
| Tests pass | PASS (59 Python, 10 UI, 1 real E2E) |
| Documentation matches implementation | PASS |
| Deployment instructions reproducible | PASS (clean-environment verification) |
| Known limitations disclosed | PASS |

**Final verdict: project engineering is complete; the ML product is NOT complete.**
