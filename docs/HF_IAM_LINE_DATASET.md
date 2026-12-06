# Hugging Face IAM-line Dataset — Local Copy

**Source:** `https://huggingface.co/datasets/Teklia/IAM-line`
**Downloaded:** 2026-12-06
**Local path:** `handwriting-recognition/dataset/iam_hf/` (gitignored)
**Download method:** direct HTTPS from Hugging Face `resolve/main`, explicit user approval. No authentication was bypassed.

## Files and verified checksums

| File | Bytes | SHA-256 |
|---|---:|---|
| `README.md` | 2,136 | `8f53a7d096539815c7bcc53ba3eb38a81516cbfce14cc281f2057e40a2e386e1` |
| `data/train.parquet` | 167,218,165 | `c9a8f3192f1ac13c54bd900b3e9dcfa9351060b852b0a95e4dff1cf7dd713c89` |
| `data/validation.parquet` | 24,747,019 | `2d197f94c94fe27a8279a3c4e79e3f84cff7afdff2cf617110976595962f6fab` |
| `data/test.parquet` | 73,604,748 | `589e05a7db328287d380f33ebc566ebba43baf9f879eb7e102b2706a4212f61b` |

Sizes were checked against the Hugging Face repository API before renaming `.part` files. Total: ~265 MB.

## Schema (from the dataset card)

- `image`: PIL image, RGB, fixed height 128 px
- `text`: transcription string
- Declared splits: train 6,482 / validation 976 / test 2,915 (10,373 total)

## Licensing / attribution caveat

The Hugging Face card declares `license: mit`, but it points to the original IAM Handwriting Database, which is generally **non-commercial research only**. This conflict is not resolved here. The original IAM homepage and paper are listed in the downloaded README. Treat this copy as research-only until the owner confirms the applicable terms.

## Important compatibility note

This dataset contains only `image` + `text`. It does **not** include writer IDs, `forms.txt`, `lines.txt`, `words.txt`, or the official writer-independent partition files required by `dataset/iam.py` and `dataset/iam_dataset.py`. A separate parquet adapter would be needed, and writer-level leakage checks cannot be reproduced from this copy.

## Verification run (2026-12-06)

Command: `.venv\Scripts\python.exe scripts/verify_hf_iam.py`

- Declared vs actual counts: train 6,482/6,482, validation 976/976, test 2,915/2,915 — all match.
- Decode failures: 0 in every split; empty transcriptions: 0 in every split.
- Exact image-hash overlap between splits: train/val 0, train/test 0, val/test 0.
- Duplicate transcriptions within train: 436; within test: 2 (repeated text is not itself a split leak).
- All images have height 128 px; at the configured target height 48, observed maximum scaled widths are 1,885 train / 1,547 val / 1,638 test px.
- `preprocessing.max_output_width_px` was raised from 1024 to 2560 and `target_height_px` lowered from 64 to 48 for CPU feasibility; the latest verification reports zero width-overflow samples.
- Writer distribution and writer-level split integrity are **not verifiable** from this mirror.

Artifacts: `reports/iam_hf_data_quality_report.md`, `reports/manifests/iam_hf_{train,val,test}.jsonl`, `reports/figures/iam_hf_*.png`.

No files were used for training yet.
