# Roman Pashto text generator

Streamlit app for the small character-level GPT trained in `RomanPashtoGPT (1).ipynb`.

## Run

```powershell
.\.venv\Scripts\streamlit.exe run app.py
```

Then open <http://localhost:8501>.

## Recreate the environment

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

The app loads `pashto_gpt.pt`, or falls back to the included `pashto_gpt (2).pt` checkpoint.

## Train locally on all Excel files

Place the `Serial *.xlsx` files in subfolders and run:

```powershell
.\.venv\Scripts\python.exe train.py
```

`train.py` reads the `Transliteration` column from every `.xlsx` file under the project folder, trains on a 90/10 split, and saves the best model to `pashto_gpt.pt` plus `training_history.json`.

## Evaluate accuracy and confusion matrix

```powershell
.\.venv\Scripts\python.exe evaluate.py
```

This writes validation loss/perplexity, top-1/top-5 next-character accuracy, per-character precision/recall/F1, and a confusion matrix heatmap/CSV/report to `eval_new/`.
