# Pen2Pixel

**Handwritten text-line recognition — research prototype**

Pen2Pixel turns an image of a single handwritten English line into editable digital text. It combines a React web UI, a FastAPI inference service and a PyTorch CNN-BiLSTM-CTC model with CTC decoding.

> **Status:** the engineering stack is integrated and tested. The current CTC checkpoint (`ctc_demo.pt`) produces genuine non-empty predictions but is still inaccurate (CER 0.5744, WER 0.9309 on the HF test split) and writer-independent evaluation remains unverified. See [Limitations](#15-limitations) and `reports/ctc_demo_evaluation.md`.

---

## 1. Project overview

The user uploads a text-line image, reviews a preview, starts recognition, then edits, copies or downloads the result. The system is modular: dataset tools, preprocessing, model, training, evaluation, inference, API and UI are separate packages.

## 2. Problem statement

Handwritten notes are not directly editable or searchable. Pen2Pixel automates transcription of one cropped line at a time, with full-page recognition deferred to a future milestone. A supporting MNIST digit classifier validates the CNN training pipeline.

## 3. Features

- Upload PNG/JPEG by button or drag-and-drop; preview and file metadata.
- Client and server validation (type, size, dimensions, blank-image detection).
- FastAPI endpoints: `/health`, `/model-info`, `/config`, `/predict`, OpenAPI docs.
- Cached inference engine; greedy CTC decoding; no fabricated confidence score.
- Editable output with copy and TXT download.
- Reproducible manifests, QA reports and experiment records.

## 4. Architecture

```text
React (frontend/dist) ──POST /predict──> FastAPI routes
                                          │
                                          ▼
                                   InferenceService
                                          │
                                          ▼
                           Inference engine (validation → preprocess
                           → CRNN-CTC → greedy decode → JSON)
```

Offline: `dataset/` → `preprocessing/` → `training/` → checkpoints → `evaluation/`. Inference never imports training code. Details: `docs/ARCHITECTURE.md`, `docs/INFERENCE.md`.

## 5. Technology stack

Python 3.13.2, PyTorch 2.15.0 (CPU), OpenCV headless, Pillow, NumPy, FastAPI, Uvicorn, PyYAML; React 19 + Vite 8 + Vitest; pytest. Pins in `handwriting-recognition/requirements*.txt` and `frontend/package-lock.json`.

## 6. Datasets and licences

| Dataset | Role | State | Licence note |
|---|---|---|---|
| MNIST | Supporting digit CNN; IDX pipeline validation | Present locally, 60k/10k, gitignored | Kaggle MNIST source referenced in `docs/REPOSITORY_AUDIT.md` |
| IAM v3.0 | Intended primary line dataset | Official data absent; acquisition checklist in `docs/IAM_ACQUISITION.md` | Non-commercial research; registration/terms required |
| Teklia/IAM-line (HF) | Available line-level mirror used for experiments | Downloaded to `dataset/iam_hf/`, gitignored | Card says MIT but original IAM is research-only — unresolved; see `docs/HF_IAM_LINE_DATASET.md` |

No dataset images are committed. Attribution and checksums are recorded in `docs/HF_IAM_LINE_DATASET.md` and `model_registry.json`.

## 7. ML methodology

- Preprocessing: grayscale, denoise, binarization, optional deskew, height normalization, aspect-ratio-preserving resize, width cap, padding with true lengths.
- Model: CNN feature extractor → bidirectional LSTM → projection to vocabulary + CTC blank; `torch.nn.CTCLoss`.
- Vocabulary: uppercase A–Z, digits, space, `. , ' -`, unknown `?`; blank index 42. See `docs/CTC_VOCABULARY.md`.
- Decoding: greedy best-path CTC. Beam search deferred.
- Seeds: 42; config-driven paths, hyperparameters and limits.

## 8. Model evaluation results

| Model | Metric | Actual result |
|---|---|---|
| Digit CNN | MNIST test accuracy / macro F1 | **0.9884 / 0.9884** (10,000 samples) |
| CTC baseline (HF test) | CER / WER / exact match | 0.9890 / 0.9999 / 0.0000 (2,915 samples) |
| CTC demo, 3 epochs + augmentation (HF test) | CER / WER / exact match | **0.5744 / 0.9309 / 0.0000** (2,912 evaluated; 3 infeasible excluded) |

These are real measured results from `reports/digit_evaluation.md`, `reports/ctc_final_evaluation.md` and `reports/ctc_demo_evaluation.md`. The line model is still not accurate enough for production; writer-independent evaluation is **not** verified for the HF mirror.

Genuine API output on `reports/fixtures/real_iam_line.png` (garbled, but non-empty and unedited):

```text
SSMEDESS IEEHE BETE THAN EMETAETS MERS ANS HEN ANSE , OATS NDED.
```

## 9. Installation

```powershell
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r handwriting-recognition/requirements.txt -r handwriting-recognition/requirements-dev.txt
cd handwriting-recognition\frontend
npm ci
```

Full details: `docs/REPRODUCIBILITY.md`.

## 10. Training

```powershell
cd handwriting-recognition
..\.venv\Scripts\python.exe -m training.mnist_digit
..\.venv\Scripts\python.exe scripts/run_ctc_experiments.py
```

The CTC experiments require the downloaded HF dataset. Official IAM training requires licensed data and the `dataset/iam/` layout.

## 11. Inference

```python
from inference import recognize_line
result = recognize_line(image_bytes)
print(result.text, result.to_dict())
```

Model artifacts are local and gitignored. The default checkpoint is `ctc_demo.pt`. See `docs/MODEL_ARTIFACTS.md` and verify with `python scripts/verify_model_artifact.py ctc_demo`.

## 12. Backend

```powershell
cd handwriting-recognition
..\.venv\Scripts\python.exe -m uvicorn backend.app:app --host 127.0.0.1 --port 8000
```

OpenAPI docs at `/docs`. See `docs/API.md`.

## 13. Frontend

```powershell
cd handwriting-recognition\frontend
npm run dev      # development, proxies API to port 8000
npm run build    # production bundle served by FastAPI
npm test         # unit tests
```

See `docs/FRONTEND.md`.

## 14. Visuals and screenshots

Real, generated figures (no fabricated UI screenshots are available):

![MNIST samples](reports/figures/mnist_sample_grid.png)

![MNIST class distribution](reports/figures/mnist_class_distribution.png)

![IAM-line samples](reports/figures/iam_hf_sample_grid.png)

![CTC error examples](reports/figures/ctc_error_examples.png)

## 15. Limitations

- Current CTC checkpoint is effectively untrained; output is not useful recognition text.
- Writer-independent split verification requires official IAM writer IDs, absent from the HF mirror.
- HF dataset licence conflict is unresolved; treat as research-only.
- CPU-first; no verified GPU acceleration.
- No authentication; research prototype only.
- Full-page recognition, multi-language, PDF support and beam search are future work.

## 16. Future improvements

Train on official writer-independent IAM with more epochs and controlled hyperparameter search; add beam search and language-model rescoring; acquire browser screenshots; add authentication and deployment hardening after product approval.

## 17. Acknowledgements

IAM Handwriting Database (IAPR TC11 / University of Bern), MNIST, Teklia/IAM-line maintainers, PyTorch, FastAPI, React teams. Project code is MIT licensed; dataset terms remain those of their respective owners.

---

**Verification:** 59 Python tests, 10 UI unit tests and 1 real end-to-end test passing at last QA; see `reports/FINAL_QA_REPORT.md`. CI configuration in `.github/workflows/ci.yml`. Deployment guide in `docs/DEPLOYMENT.md`.
