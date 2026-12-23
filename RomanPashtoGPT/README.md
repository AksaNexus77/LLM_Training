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
