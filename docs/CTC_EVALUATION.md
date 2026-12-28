# CTC Evaluation Rules and Milestone 7 Record

## Normalization rules

Applied identically to reference transcriptions and greedy-decoded predictions:

1. Uppercase all characters (`CTCVocabulary.normalize`).
2. Strip leading/trailing whitespace.
3. Collapse repeated whitespace to a single space.
4. Preserve spaces and the configured punctuation `. , ' -`.
5. Characters outside the vocabulary map to `?` before decoding; predictions never emit the CTC blank token.

These rules are implemented in `evaluation/evaluate_hf_line.py::normalize` and documented in the final evaluation report.

## Metric definitions

- **CER:** character-level Levenshtein distance / reference character count, summed across lines.
- **WER:** word-level Levenshtein distance / reference word count, summed across lines.
- **Exact line match rate:** fraction of normalized reference/prediction pairs equal after normalization.
- **Operation counts:** substitutions, deletions and insertions from one optimal Levenshtein alignment.
- **Validation loss:** mean CTC loss on the validation subset during training.

## Split policy

- Training used 1,000 lines from the declared HF `train` split; validation used 200 lines from the declared `val` split.
- The full 2,915-line `test` split was evaluated **once**, after model selection by validation CER.
- Exact image-hash overlap between declared splits was zero in `reports/iam_hf_data_quality_report.md`.
- **Writer-independent evaluation cannot be verified**: this HF mirror has no writer IDs. Acceptance for that criterion is BLOCKED, not passed.

## Experiments

| Experiment | Channels | Hidden | Dropout | LR | Val CER | Wall seconds |
|---|---|---:|---:|---:|---:|---:|
| baseline | [16, 32] | 64 | 0.0 | 0.001 | 1.0000 | 75.9 |
| improved | [32, 64] | 128 | 0.1 | 0.0005 | 0.9897 | 163.0 |

Selected: **improved**, by lower validation CER. No claim of meaningful improvement is made.

## Final test result

- CER 0.9890, WER 0.9999, exact match 0.0000 on 2,915 test lines.
- The selected model is effectively untrained; see `reports/ctc_error_analysis.md`.
- No beam search or systematic hyperparameter sweep was run; only two controlled configurations were compared.

## Training-only augmentation and CTC feasibility

- `preprocessing/augment.py` is now wired into `collate_ctc(..., augment=True)` and used **only** by the training DataLoader. Validation and inference call `augment=False`; tests verify the difference.
- Before training, `_feasible_indices` in `training/line_ctc.py` checks every train/validation sample's downsampled CTC time steps against encoded target length. Empty transcriptions and samples where `ctc_time < target_length` are **excluded and counted explicitly** in the training log, rather than crashing mid-epoch or being silently dropped.
- `collate_ctc` still raises `InfeasibleAlignmentError` if an infeasible sample ever reaches it.

## Follow-up demo run (2026-12-28)

After wiring training-only augmentation and feasibility filtering, a 3-epoch CPU run on 4,000 HF training lines (height 32, lr 0.002, 60,571 parameters) produced `ctc_demo.pt`:

- Validation CER: **0.5232** (down from 0.9897 in the earlier 1-epoch baseline)
- Test CER: **0.5744**, WER **0.9309**, exact match **0.0000** on 2,912 evaluated lines (3 infeasible lines excluded and reported)
- All 12 checked test lines produced genuine non-empty predictions (`reports/ctc_demo_predictions.md`), though still garbled
- Default API checkpoint updated to `ctc_demo.pt`

This is a real improvement in CER/WER and useful output presence, but not production-quality recognition; writer independence remains unverifiable.

## Known limitations

- No writer IDs → no writer-independent split guarantee.
- One epoch and 1,000 training samples chosen for CPU feasibility, not convergence.
- Image height 48 and width cap 2560 were required to fit real HF images.
- The licensing conflict for the HF mirror remains unresolved; treat as research-only.
- No result here demonstrates English handwritten line recognition quality.
