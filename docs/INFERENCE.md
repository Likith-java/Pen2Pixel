# Pen2Pixel Reusable Inference Engine

## Architecture

Inference is isolated from training — no module under `inference/` imports `training.*`.

| Responsibility | Module |
|---|---|
| Input validation | `inference/validation.py` |
| Safe checkpoint loading | `inference/checkpoint.py` |
| Prediction orchestration + cache | `inference/engine.py` |
| Typed errors | `inference/errors.py` |
| Model definition | `models/crnn_ctc_model.py` |
| Vocabulary/decoding | `models/vocab.py`, `models/decoding.py` |
| Preprocessing | `preprocessing/preprocess.py` |

## Checkpoint safety

- `torch.load(..., map_location="cpu", weights_only=True)` — no arbitrary object deserialization.
- Verifies: file existence, required keys, architecture `crnn_ctc`, vocabulary compatibility, model configuration/state match, parameter count and CPU device support.
- Model architecture is reconstructed from the checkpoint's own config; preprocessing also uses the checkpoint's config so train/serve settings stay aligned.
- Live config supplies input validation policy (formats, size limits, blank-image threshold).

## Usage

```python
from inference import recognize_line

result = recognize_line(image_bytes)  # cached model, loaded once
print(result.text)
print(result.to_dict())
```

`LineRecognizer(...)` can be instantiated directly; `get_recognizer(...)` caches one instance per checkpoint path so weights are not reloaded per request.

## Response fields

`text`, `request_id`, `model_id`, `elapsed_ms`, `preprocessing_ms`, `inference_ms`, `model_loading_ms`, `vocabulary_size`, `blank_index`, `warnings`.

`model_loading_ms` is measured when the engine is created; cached requests report the original value.

## Error handling

| Error | Cause |
|---|---|
| `ImageValidationError` | unsupported/corrupt format, too small, too large, blank image, bad array shape |
| `CheckpointError` | missing/corrupt checkpoint, unsupported architecture, state/config mismatch |
| `VocabularyMismatchError` | checkpoint vocabulary differs from live config |
| `InferenceError` | unexpected failure during prediction |

## Measured CPU benchmark

Run: `.venv\Scripts\python.exe scripts/benchmark_inference.py`

| Stage | Mean over 5 runs |
|---|---:|
| Model loading | 86.2 ms (first call only) |
| Preprocessing | 2.7 ms |
| Inference | 10.1 ms |
| Total prediction | 12.9 ms |

These are real measurements on a generated 800×128 grayscale PNG, not estimates. See `reports/inference_benchmark.md`.

## Limitations

- The selected CTC checkpoint is effectively untrained (see `reports/ctc_error_analysis.md`); predictions are not useful recognition output yet.
- The HF mirror has no writer IDs, so writer-independent evaluation remains unverified.
- CUDA is not used or verified.
- Unsupported characters decode as `?`; the result includes a warning when that token is emitted.
