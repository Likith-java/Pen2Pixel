# CTC Model Comparison and Selection

Selection was made on validation CER only; the test split was not used for tuning.

| Experiment | Validation CER | Selected |
|---|---:|---|
| baseline | 1.0000 | False |
| improved | 0.9897 | True |

**Selected model:** `improved` because it achieved the lowest validation CER (0.9897). No improvement is claimed beyond that measured difference.

## Limitations

- The HF mirror has no writer IDs; writer-independent evaluation cannot be verified.
- Experiments used a fixed 1,000-sample training subset for CPU feasibility.
- No beam search was evaluated; only greedy decoding was used.
- One epoch per configuration; this is a baseline comparison, not a converged model.
