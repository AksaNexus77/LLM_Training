# English-to-Urdu Translation System (Seq2Seq with Attention)

A university Artificial Neural Network project that trains its own translation network with TensorFlow/Keras. No pretrained model or translation service is used.

## Problem statement
Translate short English sentences into Urdu. The two languages use different scripts and word order, so word-by-word substitution fails.

## Features
Automatic Kaggle download, cleaning and leakage-safe split, BiLSTM encoder, LSTM decoder with Luong attention, masked training with early stopping, greedy and beam decoding, BLEU evaluation, CLI, Streamlit app and notebook.

## Architecture
English words are embedded and read by a bidirectional LSTM (256 units each way). Its joined final states start a 512-unit LSTM decoder. At each step the decoder scores every encoder output (`decoder · W · encoder`), applies softmax with padding masked, and combines the weighted context with its own output to predict the next Urdu word. This avoids forcing the whole sentence through one vector.

## Structure
```
app.py  train.py  evaluate.py  translate.py
translation/   config, data, model, training, inference
checkpoints/   weights, vocabularies, model settings, data splits
notebooks/     English_to_Urdu_Translation.ipynb
outputs/       history, curves, statistics, BLEU report, samples
```

## Dataset
[Parallel corpus for English & Urdu language](https://www.kaggle.com/datasets/zainuddin123/parallel-corpus-for-english-urdu-language) on Kaggle (files `english-corpus.txt` and `urdu-corpus.txt`, described there as over 24,000 sentence pairs). Check the license on that page before redistributing. It is cached in `~/.cache/english_urdu_translation`, outside the repository.

## Installation
Python 3.10 to 3.12 is recommended.
```
python -m venv .venv
.venv\Scripts\activate          (Windows)
source .venv/bin/activate       (Linux/macOS)
pip install -r requirements.txt
```

## Kaggle authentication
1. Sign in at kaggle.com, open Settings, then the API section, and create a token.
2. Use whichever form Kaggle gives you:
   - API token string: set the environment variable `KAGGLE_API_TOKEN` (PowerShell: `$env:KAGGLE_API_TOKEN="..."`; bash: `export KAGGLE_API_TOKEN=...`), or save it in `~/.kaggle/access_token`. This needs a recent `kaggle` package.
   - `kaggle.json` file: put it in `~/.kaggle/` (Windows: `C:\Users\<you>\.kaggle\`). On Linux/macOS run `chmod 600 ~/.kaggle/kaggle.json`.

Never copy a token into the project, the notebook or a screenshot.

## Training
```
python train.py --epochs 1 --limit 2000      (quick check first)
python train.py                              (full run)
python train.py --batch-size 32              (if memory runs out)
```
A GPU (for example Google Colab) is strongly advised. Starting a training run deletes the previous weights, so copy `checkpoints/` first if you want to keep a model.

## Evaluation
```
python evaluate.py
python evaluate.py --limit 200               (faster: fewer sentences for BLEU)
```
Reports are written to `outputs/`. Test loss and accuracy always use the whole test split.

## Command line
```
python translate.py --text "How are you?"
python translate.py --text "How are you?" --method beam --beam-width 5
```

## Web app
```
streamlit run app.py
```

## Notebook
```
jupyter notebook notebooks/English_to_Urdu_Translation.ipynb
```

## Limitations
Small dataset, word-level vocabulary (rare words are unknown), 20-word limit, single-reference BLEU, and no input feeding. BLEU and token accuracy do not prove that a translation is correct.
