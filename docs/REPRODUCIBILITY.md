# Reproducibility

## Verified environment

| Component | Version used |
|---|---|
| Python | 3.13.2 (CPython, Windows 11 x64) |
| Node | 24.11.1, npm 11.6.2 |
| PyTorch | 2.15.0+cpu |
| NumPy | 2.3.3 |
| Pillow | 13.0.0 |
| OpenCV | opencv-python-headless 5.1.0.95 |
| FastAPI | 0.156.8 |
| Uvicorn | 0.54.0 |
| PyYAML | 6.0.3 |
| pytest | 9.1.1 |
| React | 19.3.1 (Vite 8.4.1) |

Exact pins are in `handwriting-recognition/requirements*.txt` and `frontend/package-lock.json`.

## Install

```powershell
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r handwriting-recognition/requirements.txt -r handwriting-recognition/requirements-dev.txt
cd handwriting-recognition\frontend
npm ci
```

## Datasets

- **MNIST:** local IDX files in `handwriting-recognition/dataset/mnist/` (60,000 train / 10,000 test). Verified by `dataset/idx.py`; never downloaded again.
- **IAM line mirror:** Teklia/IAM-line from Hugging Face, downloaded with explicit approval into `handwriting-recognition/dataset/iam_hf/` (parquet, ~265 MB). Declared splits 6,482 / 976 / 2,915. No writer IDs — writer-independent evaluation is not possible from this mirror. See `docs/HF_IAM_LINE_DATASET.md`.
- **Official IAM:** still required for defensible writer-independent evaluation. See `docs/IAM_ACQUISITION.md`.

## Seeds and splits

- Global seed: `random.seed` in `configs/default.yaml` (42).
- Digit CNN: seeded 55,000 / 5,000 split of the official MNIST train set; official test untouched until final evaluation.
- CTC experiments: fixed 1,000 train / 200 validation samples from declared HF splits; full test split evaluated once after model selection.

## Commands actually used

```powershell
# Dataset verification and manifests
.venv\Scripts\python.exe scripts/build_data_manifests.py
.venv\Scripts\python.exe scripts/verify_hf_iam.py

# EDA and digit baseline
.venv\Scripts\python.exe scripts/run_eda.py
cd handwriting-recognition; ..\.venv\Scripts\python.exe -m training.mnist_digit; ..\.venv\Scripts\python.exe -m evaluation.evaluate_digit; cd ..

# CTC experiments and final evaluation
.venv\Scripts\python.exe scripts/run_ctc_experiments.py

# Inference and QA
.venv\Scripts\python.exe scripts/benchmark_inference.py
.venv\Scripts\python.exe scripts/qa_performance.py
.venv\Scripts\python.exe -m pytest -q
cd handwriting-recognition\frontend; npm test; npm run build
```

Artifact reproduction: run the training commands above, then

```powershell
.venv\Scripts\python.exe scripts/verify_model_artifact.py ctc_improved
```

All preprocessing settings used for training are stored inside each checkpoint; inference reuses them. Input validation settings come from the live config.
