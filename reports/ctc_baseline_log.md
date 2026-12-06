# CNN-BiLSTM-CTC Line Training Log

All numbers below are measured during this run. No test-split data is used for training decisions.

- Device: cpu
- Batch size: 8
- Learning rate: 0.001
- Epochs configured: 1
- Model parameters: 60571
- Dataset source: hf
- Train samples: 1000; validation samples: 200
- Writer IDs available: False
- Vocabulary size: 42; blank index: 42
- Early-stopping patience: 0
- Resumed from: none

| Epoch | Train loss | Val loss | Val CER | Val WER | Epoch seconds | Train img/s | Val decode s | Peak Python MB |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 4.0729 | 3.1017 | 1.0000 | 1.0000 | 69.7 | 14.4 | 0.022 | 6.1 |

## Final validation predictions (normalized reference / prediction)

- `IT WAS A SPLENDID INTERPRETATION OF THE` / ``
- `SYMPATHETIC C O . PAUL DANEMAN GAVE ANOTHER` / ``
- `PART . THE REST OF THE CAST WERE WELL CHOSEN ,` / ``
- `WITH JAMES MAXWELL MAKING A FINE JOB OF THE` / ``
- `" THE LITTLE KEY . "` / ``

## Notes

- CTC input lengths are computed after CNN downsampling, not from raw image width.
- Infeasible alignments raise an explicit error during batching instead of being ignored.
- Memory is Python `tracemalloc` peak only, not total process RSS.
- No IAM test split was used for training or model selection.
- Writer-independent split integrity is NOT verifiable for the Hugging Face mirror (no writer IDs).
