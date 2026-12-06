# IAM-line (Hugging Face) — Data Quality Verification

Source: `https://huggingface.co/datasets/Teklia/IAM-line`.
These statistics were computed from the downloaded parquet rows. No data was fabricated.

**Important:** this is a line-level mirror, not the official full IAM database. It contains no writer IDs, forms or official annotation files, so **writer-level split integrity cannot be verified**. The MIT tag on the mirror conflicts with the original IAM non-commercial research terms; treat this as research-only.

## Split counts (declared vs actual)

| Split | Declared | Actual | Match | Decode failures | Empty transcriptions | Duplicate image hashes | Duplicate transcriptions | Width-overflow samples |
|---|---:|---:|---|---:|---:|---:|---:|---:|
| train | 6482 | 6482 | True | 0 | 0 | 0 | 436 | 2130 |
| val | 976 | 976 | True | 0 | 0 | 0 | 0 | 378 |
| test | 2915 | 2915 | True | 0 | 0 | 0 | 2 | 777 |

Configured width cap after height normalization: 1024 px. Observed maximum scaled widths: train=2514, val=2063, test=2184. A non-zero overflow count means those lines would be rejected by the current preprocessing policy. A cap of at least 2514 px is required to keep all observed samples.

## Image geometry and text

| Split | Top dimensions | Top aspect ratios | Text length min/mean/max |
|---|---|---|---|
| train | {(1738, 128): 13, (1858, 128): 13, (1571, 128): 12, (1768, 128): 12, (1657, 128): 12, (1933, 128): 11, (1645, 128): 11, (1827, 128): 11, (1719, 128): 11, (1799, 128): 11} | {'12.27': 18, '16.02': 18, '14.27': 18, '13.45': 18, '12.95': 18, '14.52': 17, '14.16': 16, '10.48': 15, '11.80': 15, '12.45': 15} | 1/43.39/80 |
| val | {(1792, 128): 5, (1674, 128): 4, (1911, 128): 4, (2021, 128): 4, (1614, 128): 3, (1656, 128): 3, (2107, 128): 3, (1745, 128): 3, (1773, 128): 3, (2305, 128): 3} | {'14.00': 5, '13.08': 4, '11.27': 4, '13.38': 4, '14.93': 4, '13.77': 4, '11.66': 4, '16.27': 4, '15.88': 4, '15.79': 4} | 4/43.11/72 |
| test | {(1657, 128): 8, (1799, 128): 7, (1720, 128): 7, (1466, 128): 7, (1674, 128): 6, (1670, 128): 6, (1659, 128): 6, (1615, 128): 6, (1344, 128): 6, (1578, 128): 6} | {'13.05': 10, '12.66': 10, '11.48': 10, '12.95': 10, '12.05': 9, '14.12': 9, '11.45': 9, '11.66': 9, '14.34': 9, '14.05': 8} | 5/43.09/93 |

Top train characters: ' ':48629, 'e':28050, 't':19796, 'a':17620, 'o':16008, 'n':15562, 'i':15237, 'r':13869, 's':13752, 'h':11938, 'l':8850, 'd':8249, 'c':5905, 'u':5642, 'm':5294, 'f':4806, 'p':4166, 'g':4017, 'y':3998, 'w':3948.

## Split overlap (exact image SHA-256)

| Pair | Overlapping images |
|---|---:|
| train_vs_val | 0 |
| train_vs_test | 0 |
| val_vs_test | 0 |

Zero overlap above means no identical image bytes appear in two splits; it is **not** proof of writer-independent partitioning, which requires writer IDs.

## Figures

- `reports/figures/iam_hf_sample_grid.png`
- `reports/figures/iam_hf_dimensions.png`
- `reports/figures/iam_hf_aspect_ratios.png`
- `reports/figures/iam_hf_text_lengths.png`
- `reports/figures/iam_hf_character_frequency.png`

## Manifests

- `reports/manifests/iam_hf_train.jsonl` (6482 records)
- `reports/manifests/iam_hf_val.jsonl` (976 records)
- `reports/manifests/iam_hf_test.jsonl` (2915 records)

## Limitations

- No writer distribution can be reported from this mirror.
- No form/word hierarchy is available.
- Official writer-independent split files are absent, so the repository's official IAM parser remains blocked.
- Duplicate detection is exact-byte SHA-256 only.
