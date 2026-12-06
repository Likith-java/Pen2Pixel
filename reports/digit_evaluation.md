# MNIST Digit CNN — Test Evaluation

**Scope:** supporting character-recognition experiment only. These results do **not** demonstrate English handwritten line recognition.

- Checkpoint: `handwriting-recognition/models/saved/digit_cnn.pt`
- Device: cpu
- Test samples: 10000 (official MNIST test split, untouched during training)
- Accuracy: 0.9884
- Macro precision: 0.9884
- Macro recall: 0.9884
- Macro F1: 0.9884

## Class-wise performance

| Class | Precision | Recall | F1 | Support |
|---:|---:|---:|---:|---:|
| 0 | 0.9839 | 0.9959 | 0.9899 | 980 |
| 1 | 0.9982 | 0.9885 | 0.9934 | 1135 |
| 2 | 0.9922 | 0.9893 | 0.9908 | 1032 |
| 3 | 0.9891 | 0.9911 | 0.9901 | 1010 |
| 4 | 0.9959 | 0.9847 | 0.9903 | 982 |
| 5 | 0.9910 | 0.9888 | 0.9899 | 892 |
| 6 | 0.9958 | 0.9812 | 0.9884 | 958 |
| 7 | 0.9724 | 0.9951 | 0.9837 | 1028 |
| 8 | 0.9796 | 0.9856 | 0.9826 | 974 |
| 9 | 0.9861 | 0.9832 | 0.9846 | 1009 |

## Confusion matrix (rows = actual, columns = predicted)

| | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 976 | 0 | 0 | 0 | 0 | 1 | 0 | 2 | 1 | 0 |
| 1 | 0 | 1122 | 1 | 0 | 0 | 0 | 3 | 5 | 4 | 0 |
| 2 | 0 | 0 | 1021 | 0 | 1 | 0 | 0 | 7 | 3 | 0 |
| 3 | 0 | 0 | 1 | 1001 | 0 | 2 | 0 | 5 | 1 | 0 |
| 4 | 0 | 0 | 0 | 1 | 967 | 0 | 0 | 0 | 3 | 11 |
| 5 | 2 | 0 | 0 | 5 | 0 | 882 | 1 | 0 | 0 | 2 |
| 6 | 8 | 2 | 1 | 0 | 1 | 3 | 940 | 0 | 3 | 0 |
| 7 | 0 | 0 | 3 | 1 | 0 | 0 | 0 | 1023 | 1 | 0 |
| 8 | 4 | 0 | 2 | 2 | 1 | 1 | 0 | 3 | 960 | 1 |
| 9 | 2 | 0 | 0 | 2 | 1 | 1 | 0 | 7 | 4 | 992 |
