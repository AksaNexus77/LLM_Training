# Evaluation - pashto_gpt.pt

- Data files: Serial 1-1000.xlsx, Serial 1001-2000.xlsx, Serial 2001-3000.xlsx
- Validation sentences: 298
- Validation characters: 13,771
- Next-character positions evaluated: 13,696
- Vocabulary size: 63
- Validation loss: 1.5175
- Validation perplexity: 4.56
- Top-1 accuracy: 55.20%
- Top-5 accuracy: 85.72%
- Accuracy excluding space/newline: 48.66%
- Macro precision / recall / F1: 0.364 / 0.300 / 0.310
- Weighted F1: 0.536

## Confusion matrix

![Confusion matrix](confusion_matrix.png)

Full 63x63 counts are in `confusion_matrix.csv`.

## Top 15 most frequent confusions (true -> predicted)

| True | Predicted | Count |
|---|---|---:|
| `o` | `a` | 241 |
| `e` | `a` | 194 |
| `a` | `␣` | 134 |
| `a` | `h` | 126 |
| `i` | `a` | 122 |
| `r` | `␣` | 93 |
| `h` | `a` | 86 |
| `a` | `o` | 82 |
| `␣` | `a` | 78 |
| `d` | `h` | 77 |
| `y` | `␣` | 74 |
| `r` | `a` | 70 |
| `k` | `d` | 69 |
| `u` | `a` | 69 |
| `a` | `e` | 67 |

## Per-class metrics (20 most frequent characters)

| Char | Support | Precision | Recall | F1 |
|---|---:|---:|---:|---:|
| `a` | 2927 | 0.670 | 0.752 | 0.709 |
| `␣` | 2271 | 0.687 | 0.832 | 0.752 |
| `h` | 829 | 0.489 | 0.689 | 0.572 |
| `r` | 642 | 0.560 | 0.444 | 0.495 |
| `o` | 556 | 0.486 | 0.282 | 0.357 |
| `e` | 540 | 0.571 | 0.374 | 0.452 |
| `k` | 514 | 0.340 | 0.354 | 0.347 |
| `d` | 486 | 0.257 | 0.463 | 0.331 |
| `w` | 465 | 0.377 | 0.512 | 0.434 |
| `l` | 432 | 0.588 | 0.417 | 0.488 |
| `n` | 430 | 0.599 | 0.407 | 0.485 |
| `y` | 403 | 0.457 | 0.293 | 0.357 |
| `t` | 372 | 0.394 | 0.328 | 0.358 |
| `s` | 362 | 0.300 | 0.260 | 0.279 |
| `g` | 327 | 0.703 | 0.636 | 0.668 |
| `i` | 299 | 0.375 | 0.171 | 0.234 |
| `\n` | 296 | 0.914 | 0.865 | 0.889 |
| `m` | 255 | 0.487 | 0.224 | 0.306 |
| `.` | 253 | 0.421 | 0.573 | 0.486 |
| `p` | 207 | 0.229 | 0.213 | 0.221 |
