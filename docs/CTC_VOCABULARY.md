# CTC Vocabulary and Label Handling

**Status:** Implemented in `models/vocab.py`; configuration in `configs/default.yaml`.

## Character set

| Category | Characters | Treatment |
|---|---|---|
| Letters | `A`–`Z` | In vocabulary. Transcripts are uppercased before encoding. |
| Digits | `0`–`9` | In vocabulary. |
| Space | ` ` | In vocabulary as a real token; decoded text preserves word separation. |
| Punctuation | `.` `,` `'` `-` | In vocabulary and preserved. Other punctuation is not supported. |
| Unknown | `?` | In vocabulary. Any character outside the above maps to `?` and the count is reported by `CTCVocabulary.encode`. |
| Blank | `~` | **Not** in the vocabulary; CTC blank index is `len(vocab)` (42 with the current config). It is never emitted in decoded text. |

## Consistency rules

- Training, validation and inference all build the vocabulary from the same config or from the checkpoint's serialized `vocab` payload.
- `encode()` uppercases text, maps unsupported characters to the unknown index, and returns the count of such substitutions.
- `decode()` drops only the blank index and maps every other index through `index_to_char`; out-of-range indices raise an error rather than being silently replaced.
- Greedy CTC decoding merges repeated characters and removes blanks (`models/decoding.py`).
- Checkpoints store the full vocabulary via `CTCVocabulary.to_dict()` so inference does not depend on a potentially changed config.

## Limitations

- Uppercasing loses case information; this was a deliberate baseline decision (D-04) pending verification against licensed IAM transcripts.
- The unknown token collapses all unsupported characters; it must not be interpreted as exact recognition.
- The vocabulary is provisionally derived from the design decisions, not from licensed IAM transcript frequency, because IAM data is absent. It must be re-derived before real IAM training.
