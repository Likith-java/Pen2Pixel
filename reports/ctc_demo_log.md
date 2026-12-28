# CNN-BiLSTM-CTC Line Training Log

All numbers below are measured during this run. No test-split data is used for training decisions.

- Device: cpu
- Batch size: 8
- Learning rate: 0.002
- Epochs configured: 3
- Model parameters: 60571
- Dataset source: hf
- Train samples: 3999; validation samples: 500
- Excluded infeasible: train=1, val=0
- Exclusion reasons: empty transcription or CTC target longer than downsampled input
- Writer IDs available: False
- Vocabulary size: 42; blank index: 42
- Early-stopping patience: 0
- Resumed from: none

| Epoch | Train loss | Val loss | Val CER | Val WER | Epoch seconds | Train img/s | Val decode s | Peak Python MB |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 3.0065 | 2.5546 | 0.8373 | 0.9893 | 134.0 | 29.9 | 0.036 | 9.7 |
| 2 | 2.4351 | 2.0924 | 0.6616 | 0.9661 | 130.5 | 30.6 | 0.040 | 10.1 |
| 3 | 2.1095 | 1.7665 | 0.5232 | 0.9099 | 155.3 | 25.7 | 0.041 | 9.6 |

## Final validation predictions (normalized reference / prediction)

- `IT WAS A SPLENDID INTERPRETATION OF THE` / `TH NES A PAUDD NTPUNDADOAN F HEDR`
- `SYMPATHETIC C O . PAUL DANEMAN GAVE ANOTHER` / `GPTHE O THS TEMMAN GANE SNDHER`
- `PART . THE REST OF THE CAST WERE WELL CHOSEN ,` / `PT E AD TF THE ATY WEAS AD AHEAI .R`
- `WITH JAMES MAXWELL MAKING A FINE JOB OF THE` / `MTH FME THEENE MATING S TAE TEE T THE`
- `" THE LITTLE KEY . "` / `? IE ALHE TG .R`

## Notes

- CTC input lengths are computed after CNN downsampling, not from raw image width.
- Infeasible alignments raise an explicit error during batching instead of being ignored.
- Memory is Python `tracemalloc` peak only, not total process RSS.
- No IAM test split was used for training or model selection.
- Writer-independent split integrity is NOT verifiable for the Hugging Face mirror (no writer IDs).
