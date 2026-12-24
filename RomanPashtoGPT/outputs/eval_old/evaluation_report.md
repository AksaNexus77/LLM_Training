# Evaluation - pashto_gpt (2).pt

- Data files: Serial 1-1000.xlsx
- Validation sentences: 99
- Validation characters: 5,066
- Next-character positions evaluated: 4,992
- Vocabulary size: 50
- Validation loss: 1.8084
- Validation perplexity: 6.10
- Top-1 accuracy: 46.63%
- Top-5 accuracy: 80.67%
- Accuracy excluding space/newline: 39.09%
- Macro precision / recall / F1: 0.253 / 0.201 / 0.210
- Weighted F1: 0.437

## Confusion matrix

![Confusion matrix](confusion_matrix.png)

Full 63x63 counts are in `confusion_matrix.csv`.

## Top 15 most frequent confusions (true -> predicted)

| True | Predicted | Count |
|---|---|---:|
| `o` | `a` | 142 |
| `i` | `a` | 68 |
| `a` | `h` | 65 |
| `␣` | `a` | 62 |
| `a` | `␣` | 60 |
| `e` | `a` | 57 |
| `r` | `␣` | 44 |
| `n` | `␣` | 29 |
| `k` | `w` | 29 |
| `k` | `d` | 29 |
| `y` | `␣` | 28 |
| `a` | `o` | 27 |
| `o` | `␣` | 27 |
| `i` | `␣` | 25 |
| `s` | `␣` | 24 |

## Per-class metrics (20 most frequent characters)

| Char | Support | Precision | Recall | F1 |
|---|---:|---:|---:|---:|
| `a` | 1000 | 0.586 | 0.731 | 0.651 |
| `␣` | 853 | 0.606 | 0.802 | 0.690 |
| `h` | 310 | 0.439 | 0.661 | 0.528 |
| `o` | 261 | 0.376 | 0.146 | 0.210 |
| `r` | 226 | 0.356 | 0.341 | 0.348 |
| `d` | 196 | 0.234 | 0.342 | 0.278 |
| `k` | 194 | 0.213 | 0.222 | 0.217 |
| `w` | 186 | 0.362 | 0.425 | 0.391 |
| `l` | 169 | 0.469 | 0.266 | 0.340 |
| `s` | 159 | 0.159 | 0.164 | 0.161 |
| `e` | 148 | 0.638 | 0.297 | 0.406 |
| `i` | 146 | 0.240 | 0.158 | 0.190 |
| `t` | 136 | 0.305 | 0.213 | 0.251 |
| `n` | 134 | 0.422 | 0.321 | 0.364 |
| `y` | 107 | 0.182 | 0.112 | 0.139 |
| `m` | 104 | 0.312 | 0.048 | 0.083 |
| `\n` | 97 | 0.790 | 0.660 | 0.719 |
| `g` | 83 | 0.413 | 0.313 | 0.356 |
| `p` | 82 | 0.250 | 0.134 | 0.175 |
| `z` | 74 | 0.361 | 0.176 | 0.236 |
