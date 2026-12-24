# Roman Pashto text generator

Streamlit app and scripts for the small character-level GPT trained from
scratch in `notebooks/RomanPashtoGPT.ipynb`.

## Layout

```
RomanPashtoGPT/
├── app.py                  Streamlit UI
├── train.py                Training entrypoint
├── evaluate.py             Evaluation entrypoint
├── pashto_gpt/             Core package
│   ├── config.py           Paths and hyperparameters
│   ├── data.py             Excel loading, cleaning, split, tokenizer
│   ├── model.py            GPT model and checkpoint save/load
│   ├── generation.py       Text generation
│   └── training.py         Training loop
├── checkpoints/            Saved model weights
├── notebooks/              Training notebook
├── outputs/                Training history and evaluation reports
├── requirements.txt
└── .gitignore
```

## Setup

Run commands from this folder (`RomanPashtoGPT`):

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

## Run the app

```powershell
.\.venv\Scripts\streamlit.exe run app.py
```

Then open <http://localhost:8501>. The app loads
`checkpoints/pashto_gpt.pt`, falling back to `checkpoints/pashto_gpt_old.pt`.

## Train locally

Place the `Serial *.xlsx` files anywhere under this folder (for example in
`data/`), then run:

```powershell
.\.venv\Scripts\python.exe train.py
```

`train.py` reads the `Transliteration` column from every `.xlsx` file, trains
on a 90/10 split, and saves the best checkpoint to `checkpoints/pashto_gpt.pt`
and metrics to `outputs/training_history.json`. Data files are not stored in
this repository.

## Evaluate accuracy and confusion matrix

```powershell
.\.venv\Scripts\python.exe evaluate.py
```

Outputs go to `outputs/eval_new/`: validation loss/perplexity, top-1/top-5
next-character accuracy, per-character precision/recall/F1, confusion matrix
heatmap/CSV and an evaluation report.

Evaluate the older checkpoint on the first data file:

```powershell
.\.venv\Scripts\python.exe evaluate.py --ckpt checkpoints/pashto_gpt_old.pt --data first_file --outdir eval_old
```
