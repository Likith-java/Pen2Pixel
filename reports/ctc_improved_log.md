# CNN-BiLSTM-CTC Line Training Log

All numbers below are measured during this run. No test-split data is used for training decisions.

- Device: cpu
- Batch size: 8
- Learning rate: 0.0005
- Epochs configured: 1
- Model parameters: 228619
- Dataset source: hf
- Train samples: 1000; validation samples: 200
- Writer IDs available: False
- Vocabulary size: 42; blank index: 42
- Early-stopping patience: 0
- Resumed from: none

| Epoch | Train loss | Val loss | Val CER | Val WER | Epoch seconds | Train img/s | Val decode s | Peak Python MB |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 3.8630 | 3.0978 | 0.9897 | 0.9989 | 156.3 | 6.4 | 0.024 | 37.2 |

## Final validation predictions (normalized reference / prediction)

- `IT WAS A SPLENDID INTERPRETATION OF THE` / `C`
- `SYMPATHETIC C O . PAUL DANEMAN GAVE ANOTHER` / `C`
- `PART . THE REST OF THE CAST WERE WELL CHOSEN ,` / `C`
- `WITH JAMES MAXWELL MAKING A FINE JOB OF THE` / ``
- `" THE LITTLE KEY . "` / `C`

## Notes

- CTC input lengths are computed after CNN downsampling, not from raw image width.
- Infeasible alignments raise an explicit error during batching instead of being ignored.
- Memory is Python `tracemalloc` peak only, not total process RSS.
- No IAM test split was used for training or model selection.
- Writer-independent split integrity is NOT verifiable for the Hugging Face mirror (no writer IDs).
