# CTC Experiment Record

All runs use the declared HF IAM-line splits. The test split was used only once, after model selection by validation CER. Writer IDs are absent in this mirror, so writer-independent split integrity is NOT verified.

| Experiment | Seed | Train/Val samples | Channels | Hidden | Dropout | LR | Params | Wall seconds | Val CER | Val WER | Val loss |
|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| baseline | 42 | 1000/200 | [16, 32] | 64 | 0.0 | 0.001 | 60571 | 75.9 | 1.0000 | 1.0000 | 3.1017 |
| improved | 42 | 1000/200 | [32, 64] | 128 | 0.1 | 0.0005 | 228619 | 163.0 | 0.9897 | 0.9989 | 3.0978 |

## Final held-out test result (selected model only)

- Selected: **improved** (lowest validation CER)
- Checkpoint: `handwriting-recognition/models/saved/ctc_improved.pt`
- Test samples: 2915
- CER: 0.9890
- WER: 0.9999
- Exact line match: 0.0000
- Substitutions/deletions/insertions: {'substitutions': 1161, 'deletions': 123071, 'insertions': 0}
- Evaluation wall seconds: 92.3
- Report: `reports/ctc_final_evaluation.md`
- Error figure: `reports/figures/ctc_error_examples.png`
