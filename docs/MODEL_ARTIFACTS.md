# Model Artifact Management

## Policy

Large checkpoints are **not committed**. `handwriting-recognition/models/saved/` is gitignored. The repository tracks `model_registry.json` with checksums, versions, configuration summaries and evaluation metadata so locally rebuilt artifacts can be verified.

## Artifact structure

Each checkpoint is a single PyTorch `.pt` file containing:

| Field | Purpose |
|---|---|
| `model_state_dict` | Trained weights and BatchNorm buffers |
| `vocab` | Character list, blank index, unknown token (from `models/vocab.py`) |
| `config` | Full config used for training, including preprocessing settings |
| `model_config` | Architecture name and parameter count |
| `class_mapping` / metadata | Digit classes or training metadata |
| `training_metadata` | Dataset source, split sizes, seed, device, duration history |
| `versions` / metadata versions | Python, PyTorch, NumPy versions |
| `rng_state` | Resumability state (CTC checkpoints) |

`configs/default.yaml` is the deployment default; inference deliberately uses the **checkpoint's config** for preprocessing so train/serve settings stay aligned. Live config supplies input validation limits.

## Registry entries

| Artifact | Version | Status | Test result |
|---|---|---|---|
| `digit_cnn.pt` | `mnist-baseline-v1` | supporting experiment | accuracy 0.9884 on 10,000 MNIST test images |
| `ctc_demo.pt` | `line-ctc-demo-v2` | **default**, best available experimental | CER 0.5744, WER 0.9309 on 2,912 evaluated HF test lines |
| `ctc_improved.pt` | `line-ctc-improved-v1` | superseded | CER 0.9890, WER 0.9999 on 2,915 HF IAM-line test images |
| `ctc_baseline.pt` | `line-ctc-baseline-v1` | superseded | validation CER 1.0000 |

See `model_registry.json` for exact SHA-256 checksums and sizes.

## Obtaining artifacts

Artifacts are produced locally by the training commands in `docs/REPRODUCIBILITY.md`. No pre-trained weights are distributed with the repository. After training, verify integrity:

```powershell
.venv\Scripts\python.exe scripts/verify_model_artifact.py ctc_demo
```

The verifier checks file existence, size, SHA-256, architecture, vocabulary, blank index and parameter count. It uses `weights_only=True` and does not import training code.

## Required artifact for the API

`configs/default.yaml` → `inference.checkpoint_name: ctc_demo.pt`, resolved under `paths.model_dir`. If the file is missing, `/health` reports `model_ready: false` and `/model-info` and `/predict` return HTTP 503 `MODEL_UNAVAILABLE`. No fabricated prediction is produced.
