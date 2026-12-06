# CTC Error Analysis — HF IAM-line Test Split

**Source:** `reports/ctc_final_evaluation.md` (actual predictions from the selected checkpoint).
**Test samples:** 2,915.

## Dominant error type

| Metric | Value |
|---|---:|
| Substitutions | 1,161 |
| Deletions | 123,071 |
| Insertions | 0 |
| Exact line matches | 0 |
| CER | 0.9890 |
| WER | 0.9999 |

The model collapses most lines to blank or a single character (`C`). The enormous deletion count and zero insertions show that this is **under-training**, not a subtle spacing or punctuation problem. No improvement in recognition quality is claimed.

## Spacing and punctuation

- Spacing-only errors: **0**
- Punctuation-only errors: **0**

These are not meaningful here: with almost no successful full-line predictions, there are no near-correct lines in which spacing or punctuation could be isolated. This is a limitation of the current model, not evidence that spacing/punctuation handling is correct.

## Image quality

- Mean normalized image std for wrong predictions: **0.4053**
- Mean normalized image std for correct predictions: **0.0000** — there were **no** exact correct lines, so this value is a placeholder, not a measured quality comparison.

Poor-quality image failures cannot be separated from model under-training in this run.

## Unusual handwriting patterns

The test split contains long lines (up to 93 characters; aspect ratios above 18 in the verification report). The selected model produces almost no usable text even on short lines, so length-specific conclusions would be speculative. Representative reference/prediction pairs are in `reports/ctc_final_evaluation.md`; visual examples are in `reports/figures/ctc_error_examples.png`.

## Conclusion

The pipeline is functional and the metrics are genuine, but the trained model is not useful for recognition. More data, more epochs, and a proper writer-independent official IAM dataset are required before error categories can be interpreted meaningfully.
