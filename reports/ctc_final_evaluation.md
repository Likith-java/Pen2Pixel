# CNN-BiLSTM-CTC — Final Test Evaluation (HF IAM-line mirror)

**Limitation:** no writer IDs are available in this mirror, so writer-independent split integrity cannot be verified. Exact image-hash overlap was zero in the verification report, but that is not a writer-level guarantee.

- Checkpoint: `C:\Users\likit\OneDrive\Desktop\Pen2Pixel\handwriting-recognition\models\saved\ctc_improved.pt`
- Test samples: 2915
- CER: 0.9890
- WER: 0.9999
- Exact line match rate: 0.0000
- Substitutions / deletions / insertions: 1161 / 123071 / 0
- Spacing-only errors: 0; punctuation-only errors: 0
- Mean normalized image std (correct): 0.0000
- Mean normalized image std (wrong): 0.4053

Normalization: uppercase, strip, collapse repeated whitespace; spaces and `. , ' -` are preserved; unsupported characters map to `?`.

## Representative predictions

| Reference | Prediction |
|---|---|
| `ASSUREDNESS " BELLA BELLA MARIE " ( PARLOPHONE ) , A LIVELY SONG THAT CHANGES TEMPO MID-WAY .` | `C` |
| `I DON'T THINK HE WILL STORM THE CHARTS WITH THIS ONE , BUT IT 'S A GOOD START .` | `C` |
| `CHRIS CHARLES , 39 , WHO LIVES IN STOCKTON-ON-TEES , IS AN ACCOUNTANT .` | `` |
| `BECOME A SUCCESS WITH A DISC AND HEY PRESTO ! YOU 'RE A STAR ... . ROLLY SINGS WITH` | `C` |
| `TOLCH , AS HE IS KNOWN IN TIN PAN ALLEY , LIKES SONGS WITH A MONTH IN THE TITLE . HE WROTE` | `C` |
| `" MY SEPTEMBER LOVE , " THE BIG DAVID WHITFIELD HIT OF 1956 .` | `C` |
| `HE IS ALSO A DIRECTOR OF A COUPLE OF GARAGES . AND HE FINDS TIME AS WELL TO BE A LYRIC` | `C` |
| `WRITER . HE WRITES WITH TOLCHARD EVANS , COMPOSER OF " LADY OF SPAIN " AND OTHER BIG HITS .` | `C` |
| `THE NUMBERS INCLUDE " SCOTLAND THE BRAVE , " " MEN OF HARLECH , "` | `` |
| `FAY COMPTON STARS IN " NO HIDING PLACE " (I T V , 9.35 P.M. ) .` | `C` |
| `SHE PLAYS THE POSSESSIVE MOTHER OF A MAN WHOSE HOBBY REVOLVES` | `C` |
| `ROUND A DOLL'S HOUSE .` | `C` |
| `THREE PEOPLE WILL BE HYPNOTISED IN TONIGHT'S " LIFELINE "` | `C` |
| `( B B C , 10.15 ) .` | `C` |
| `" MCNAMARA'S BAND , " " GREENSLEEVES " AND " ENGLISH ROSE . "` | `C` |
| `OF RHODESIA AND NYASALAND ( 10.30 P.M. ) .` | `C` |
| `THEY WILL BE ASKED TO COMMENT ON THE DESIGN OF EVERYDAY ARTICLES` | `C` |
| `PLAYWRIGHT ARNOLD WESKER . " INSTEAD , MUGGERIDGE'S APPOINTMENT` | `C` |
| `SUCH AS A CHAIR AND A MOTOR-CAR . THE IDEA IS TO SEE WHAT HAPPENS WHEN` | `C` |
| `WILL BE WITH SIR ROY WELENSKY THE PREMIER OF THE FEDERATION` | `C` |
| `PARTS OF THE MIND NOT NORMALLY AVAILABLE WITHOUT HYPNOSIS ARE USED .` | `` |
| `I T V HAVE POSTPONED MALCOLM MUGGERIDGE'S " APPOINTMENT WITH` | `C` |
| `SUCCESS LAST NIGHT IN I T V'S " PRIVATE POTTER , " HIS` | `C` |
| `MAN COULD ONLY BE REGARDED AS A MACHINE .` | `C` |
| `DATE . " ACTOR TOM COURTENAY WAS AN OUTSTANDING` | `C` |
