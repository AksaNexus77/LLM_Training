# LLM Training

![Python](https://img.shields.io/badge/Python-3.13-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-2.x-EE4C2C?logo=pytorch&logoColor=white)
![NumPy](https://img.shields.io/badge/NumPy-2.x-013243?logo=numpy&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-App-FF4B4B?logo=streamlit&logoColor=white)

A practical learning repository documenting step-by-step implementations of natural language processing (NLP), neural network foundations, and language modeling—from simple word-level probability tables to a character-level GPT trained from scratch for Romanized Pashto text continuation.

Each lesson is self-contained and runnable on CPU, moving gradually from statistical counting methods and linear algebra to learned word embeddings, sequence-to-sequence models, and a Transformer-based language model with saved weights and a Streamlit interface.

---

## Table of Contents

- [Learning Roadmap](#learning-roadmap)
- [Interactive Tools](#interactive-tools)
- [Repository Structure](#repository-structure)
- [Installation and Setup](#installation-and-setup)
- [RomanPashtoGPT](#romanpashtogpt)
- [How to Study This Repository](#how-to-study-this-repository)
- [Future Development Roadmap](#future-development-roadmap)
- [Contributing](#contributing)
- [License](#license)

---

## Learning Roadmap

Every topic listed below is currently **implemented** in this repository. Planned topics that do not exist yet are tracked separately under [Future Development Roadmap](#future-development-roadmap).

| # | Topic | File / Directory | What It Demonstrates | Status |
|---|---|---|---|---|
| 1 | **Bigram Language Model** | [`01_bigram.py`](01_bigram.py) | Counting consecutive word pairs, converting counts to next-word probability distributions, verifying distributions sum to `1.0`, and seeded random sampling. | Completed |
| 2 | **Trigram Language Model** | [`02_trigram.py`](02_trigram.py) | Comparing 1-word (bigram) and 2-word (trigram) context windows built strictly within sentence boundaries so n-grams never cross lines. | Completed |
| 3 | **N-Gram Models** | [`03_N_Gram.py`](03_N_Gram.py) | Generalizing context length to 2-gram, 3-gram, 4-gram, and 5-gram probability tables, inspecting top next-word probabilities, and generating text from each model. | Completed |
| 4 | **Cosine Similarity** | [`04_Cosine_Similarities.py`](04_Cosine_Similarities.py) | Implementing dot product, Euclidean vector magnitude, and cosine similarity from scratch, including zero-vector handling and vocabulary ranking. | Completed |
| 5 | **Matrix Multiplication** | [`05_matrix_multiplication.py`](05_matrix_multiplication.py) | Comparing Python loops against vectorized NumPy matrix-vector multiplication (`vocabulary @ requirement`) with numerical parity checks and a `50,000 × 512` CPU benchmark. | Completed |
| 6 | **Word2Vec** | [`06_Words2Vec.py`](06_Words2Vec.py) | Skip-gram with negative sampling from scratch in NumPy (`dim=30`, `window=2`, `5` negative samples, `80` epochs, noise distribution proportional to `count^0.75`). Includes an optional comparison against pretrained `glove-wiki-gigaword-50` via `gensim` (gracefully skipped if offline). | Completed |
| 7 | **Seq2Seq (Encoder–Decoder)** | [`07_Encoder_Decoder_Seq2Seq_Practical.ipynb`](07_Encoder_Decoder_Seq2Seq_Practical.ipynb) | English-to-Urdu LSTM Encoder–Decoder built from scratch in PyTorch on 26 sentence pairs, covering preprocessing, special tokens (`PAD`, `UNK`, `SOS`, `EOS`), embeddings, teacher forcing (`0.5`), training (`80` epochs, `embed=64`, `hidden=128`), greedy translation, loss curve, architecture diagram, and token probability visualization. | Completed |
| 8 | **RomanPashtoGPT** | [`RomanPashtoGPT/`](RomanPashtoGPT/) | Modular character-level GPT (`4` layers, `4` heads, `128` embedding dim, block size `128`, `825,919` parameters) trained from scratch on Romanized Pashto sentences, complete with training/evaluation scripts, saved checkpoints, evaluation artifacts, and a Streamlit UI. | Completed |

---

## Interactive Tools

### N-Gram Language Model Playground

An interactive, browser-based learning lab located in [`playground/`](playground/) built with **HTML5**, **CSS3**, and **Vanilla JavaScript (ES6 modules)**—no frameworks or backend required.

- Train **Bigram (N=2)**, **Trigram (N=3)**, **4-Gram (N=4)**, and **5-Gram (N=5)** models directly in your browser on custom or built-in corpora (including the corpus from [`03_N_Gram.py`](03_N_Gram.py)).
- Inspect exact next-word probabilities (`Count(context, next) / Count(context)`), visual probability bars, and live `ΣP = 1.0000` checks.
- Generate text word by word with a step-by-step sampling trace and explicit handling of unseen contexts.
- Compare all four context sizes side by side and review an embedded conceptual guide with light and dark themes.

Launch locally from the repository root (required so ES modules load over HTTP):

```powershell
python -m http.server 8000
```

Then open `http://localhost:8000/playground/`. See [`playground/README.md`](playground/README.md) for usage instructions, test commands, and GitHub Pages deployment steps.

---

## Repository Structure

```text
LLM_Training/
├── .gitignore
├── 01_bigram.py
├── 02_trigram.py
├── 03_N_Gram.py
├── 04_Cosine_Similarities.py
├── 05_matrix_multiplication.py
├── 06_Words2Vec.py
├── 07_Encoder_Decoder_Seq2Seq_Practical.ipynb
├── requirements.txt
├── README.md
├── playground/                             # Interactive browser-based N-Gram playground
│   ├── index.html
│   ├── README.md
│   ├── css/
│   │   └── style.css
│   ├── js/
│   │   ├── app.js
│   │   ├── corpora.js
│   │   ├── generator.js
│   │   ├── ngram.js
│   │   ├── probability.js
│   │   └── tokenizer.js
│   └── tests/
│       └── ngram.test.mjs
└── RomanPashtoGPT/
    ├── .gitignore
    ├── README.md
    ├── app.py                              # Streamlit text-generation UI
    ├── train.py                            # Training CLI entrypoint
    ├── evaluate.py                         # Evaluation & confusion-matrix CLI entrypoint
    ├── requirements.txt                    # Pinned subproject dependencies (CPU PyTorch + Streamlit)
    ├── pashto_gpt/
    │   ├── __init__.py
    │   ├── config.py                       # Paths and model/training hyperparameters
    │   ├── data.py                         # Excel loading, cleaning, split, char vocabulary
    │   ├── model.py                        # Causal self-attention (SDPA), Transformer blocks, GPT
    │   ├── generation.py                   # Autoregressive sampling with temperature
    │   └── training.py                     # AdamW training loop, validation, early stopping
    ├── checkpoints/
    │   ├── pashto_gpt.pt                   # Latest checkpoint (vocab size 63)
    │   └── pashto_gpt_old.pt               # Earlier checkpoint (vocab size 50)
    ├── notebooks/
    │   └── RomanPashtoGPT.ipynb            # Original training & evaluation notebook
    └── outputs/
        ├── training_history.json           # Recorded validation loss/perplexity curve
        ├── training_log.txt                # Full training log with sample prompts
        ├── eval_new/                       # Saved evaluation for pashto_gpt.pt
        │   ├── classification_report.csv
        │   ├── confusion_matrix.csv
        │   ├── confusion_matrix.png
        │   ├── evaluation_report.md
        │   └── metrics.json
        └── eval_old/                       # Saved evaluation for earlier checkpoint
            ├── classification_report.csv
            ├── confusion_matrix.csv
            ├── confusion_matrix.png
            ├── evaluation_report.md
            └── metrics.json
```

> **Note:** Local environment artifacts (`.venv/`, `__pycache__/`, `.ipynb_checkpoints/`, `*.pyc`) are ignored by Git. The raw Romanized Pashto Excel dataset files (`Serial *.xlsx`) are **not** stored in this repository.

---

## Installation and Setup

All instructions below assume **Windows PowerShell**.

### 1. Clone the repository

```powershell
git clone https://github.com/AksaNexus77/LLM_Training.git
cd LLM_Training
```

### 2. Environment for Lesson Scripts & Notebooks (Root)

Root [`requirements.txt`](requirements.txt) specifies:

- `numpy>=2.0`, `torch>=2.6`, `matplotlib>=3.9`, `ipykernel>=6.29`, `nbconvert>=7.16`, `scipy>=1.14`, `gensim>=4.3`

Create and activate a virtual environment, then install dependencies:

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

If you only need CPU-only PyTorch (smaller download), install it before or in place of the default wheel as noted in `requirements.txt`:

```powershell
pip install torch --index-url https://download.pytorch.org/whl/cpu
```

### 3. Run the Lesson Scripts

```powershell
python 01_bigram.py
python 02_trigram.py
python 03_N_Gram.py
python 04_Cosine_Similarities.py
python 05_matrix_multiplication.py
python 06_Words2Vec.py
```

`01_bigram.py` through `04_Cosine_Similarities.py` use only the Python standard library. `05_matrix_multiplication.py` and `06_Words2Vec.py` require `numpy`. `06_Words2Vec.py` also tries to load `glove-wiki-gigaword-50` through `gensim`; if there is no network connection or local cache, it prints a message and skips that comparison.

### 4. Run the Notebooks

Open [`07_Encoder_Decoder_Seq2Seq_Practical.ipynb`](07_Encoder_Decoder_Seq2Seq_Practical.ipynb) or [`RomanPashtoGPT/notebooks/RomanPashtoGPT.ipynb`](RomanPashtoGPT/notebooks/RomanPashtoGPT.ipynb) in VS Code or Jupyter and select the `.venv` kernel.

To run `07_Encoder_Decoder_Seq2Seq_Practical.ipynb` headlessly with `nbconvert`:

```powershell
.\.venv\Scripts\python.exe -m jupyter nbconvert --to notebook --execute 07_Encoder_Decoder_Seq2Seq_Practical.ipynb --output 07_Encoder_Decoder_Seq2Seq_Practical.executed.ipynb
```

> Both notebooks already contain saved outputs from prior executions (18/18 code cells executed in `07_Encoder_Decoder_Seq2Seq_Practical.ipynb`; 11/11 code cells executed in `RomanPashtoGPT.ipynb`). Re-running `RomanPashtoGPT.ipynb` requires the local `.xlsx` data files described below.

---

## RomanPashtoGPT

[`RomanPashtoGPT/`](RomanPashtoGPT/) is the capstone practical project in this repository: a small **character-level GPT** trained from scratch to continue **Romanized Pashto** text.

> **Important:** RomanPashtoGPT is a **text-continuation model**, not a conversational chatbot or instruction-tuned assistant. Given a short seed string (such as `"za "`, `"da "`, or `"haga "`), it samples probable next characters up to the requested length.

### Model Architecture & Hyperparameters

Defined in [`RomanPashtoGPT/pashto_gpt/config.py`](RomanPashtoGPT/pashto_gpt/config.py) and [`RomanPashtoGPT/pashto_gpt/model.py`](RomanPashtoGPT/pashto_gpt/model.py):

- **Tokenization:** Character-level vocabulary built from the cleaned lowercase corpus (`63` characters in `pashto_gpt.pt`). Characters outside the vocabulary are ignored during generation.
- **Architecture:** Learned token and positional embeddings, `4` Pre-LN Transformer blocks with `4`-head causal self-attention using PyTorch's `F.scaled_dot_product_attention(..., is_causal=True)`, `4×` GELU MLP, final `LayerNorm`, and linear language-modeling head.
- **Dimensions:** `BLOCK_SIZE = 128`, `N_EMBD = 128`, `N_LAYER = 4`, `N_HEAD = 4`, `DROPOUT = 0.2`.
- **Parameter count:** `825,919` parameters (for the 63-character checkpoint).
- **Training defaults:** `AdamW` with `LR = 3e-4`, `BATCH_SIZE = 32`, `MAX_STEPS = 3000`, evaluation every `250` steps, gradient norm clipping at `1.0`, early-stopping patience of `6` evaluations, deterministic `90/10` sentence split (`SEED = 42`).

### Separate Subproject Environment

[`RomanPashtoGPT/requirements.txt`](RomanPashtoGPT/requirements.txt) pins exact CPU-only versions tested for the app and scripts (`streamlit==1.69.0`, `torch==2.16.0+cpu`, `pandas==3.1.2`, `openpyxl==3.1.5`, `matplotlib==3.11.2`, plus notebook packages).

```powershell
cd RomanPashtoGPT
py -3.13 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

### Run the Streamlit App

From inside `RomanPashtoGPT/`:

```powershell
.\.venv\Scripts\streamlit.exe run app.py
```

Open `http://localhost:8501` in your browser. The app:

1. Loads `checkpoints/pashto_gpt.pt` (falling back to `checkpoints/pashto_gpt_old.pt` if the primary checkpoint is missing).
2. Lets you enter a starting prompt (default `"za "`), choose output length (`50`–`500` characters, default `200`), and adjust sampling temperature (`0.2`–`1.5`, default `0.8`).
3. Generates and displays the continued text.

### Training Workflow

`train.py` is a thin wrapper around [`pashto_gpt/training.py`](RomanPashtoGPT/pashto_gpt/training.py). It recursively searches `RomanPashtoGPT/` for non-temporary `*.xlsx` files, reads the `Transliteration` column from sheet `Sheet1`, lowercases and deduplicates sentences, trains on CPU or CUDA if available, saves the best validation checkpoint to `checkpoints/pashto_gpt.pt`, and writes metrics to `outputs/training_history.json`.

Because the `.xlsx` data files are not committed to the repository, place them under `RomanPashtoGPT/` (for example `RomanPashtoGPT/data/`) before running:

```powershell
.\.venv\Scripts\python.exe train.py
```

### Evaluation Workflow & Saved Metrics

`evaluate.py` computes validation loss, perplexity, top-1/top-5 next-character accuracy, accuracy excluding space/newline, per-character precision/recall/F1, and a full confusion matrix heatmap/CSV under `outputs/<outdir>/`:

```powershell
# Evaluate latest checkpoint on all local Excel files -> outputs/eval_new/
.\.venv\Scripts\python.exe evaluate.py

# Evaluate legacy checkpoint on the first data file -> outputs/eval_old/
.\.venv\Scripts\python.exe evaluate.py --ckpt checkpoints/pashto_gpt_old.pt --data first_file --outdir eval_old
```

Re-running `evaluate.py` also requires the local `.xlsx` dataset files. The repository already includes the recorded artifacts from prior runs:

| Artifact | Checkpoint | Recorded Data Files | Val Sentences | Eval Positions | Vocab | Val Loss | Perplexity | Top-1 Acc | Top-5 Acc | Weighted F1 |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| [`outputs/eval_new/`](RomanPashtoGPT/outputs/eval_new/evaluation_report.md) | `pashto_gpt.pt` (step 3000) | `Serial 1-1000.xlsx`, `Serial 1001-2000.xlsx`, `Serial 2001-3000.xlsx` | 298 | 13,696 | 63 | 1.5175 | 4.56 | 55.20% | 85.72% | 0.536 |
| [`outputs/eval_old/`](RomanPashtoGPT/outputs/eval_old/evaluation_report.md) | `pashto_gpt (2).pt` *(archived label)* | `Serial 1-1000.xlsx` | 99 | 4,992 | 50 | 1.8084 | 6.10 | 46.63% | 80.67% | 0.437 |

*Source: [`outputs/training_history.json`](RomanPashtoGPT/outputs/training_history.json), [`outputs/eval_new/metrics.json`](RomanPashtoGPT/outputs/eval_new/metrics.json), and [`outputs/eval_old/metrics.json`](RomanPashtoGPT/outputs/eval_old/metrics.json). Training time recorded in [`outputs/training_log.txt`](RomanPashtoGPT/outputs/training_log.txt) was 1,740 seconds (~29 minutes) on an 8-thread CPU (`torch 2.16.0+cpu`).*

### Checkpoints

- `RomanPashtoGPT/checkpoints/pashto_gpt.pt` — Current checkpoint (vocab size `63`, `825,919` parameters, `~3.3 MB`).
- `RomanPashtoGPT/checkpoints/pashto_gpt_old.pt` — Earlier checkpoint retained for fallback and comparison (vocab size `50`, `~3.3 MB`).

See [`RomanPashtoGPT/README.md`](RomanPashtoGPT/README.md) for the subproject's standalone guide.

---

## How to Study This Repository

If you are learning language modeling from scratch, follow the files in numbered order:

1. **Statistical Next-Word Prediction (`01_bigram.py` → `03_N_Gram.py`)**  
   Start by seeing how a language model can be built purely by counting token sequences. Notice how larger `n` captures more context but quickly runs into unseen contexts (dead ends) on small corpora.
2. **Vector Geometry & Linear Algebra (`04_Cosine_Similarities.py` → `05_matrix_multiplication.py`)**  
   Learn why vector direction (cosine similarity) matters for meaning and why neural networks batch comparisons as matrix multiplications instead of Python loops.
3. **Learned Word Embeddings (`06_Words2Vec.py`)**  
   Train dense word vectors with skip-gram negative sampling and compare how corpus size limits similarity quality relative to pretrained GloVe vectors.
4. **Neural Sequence Modeling (`07_Encoder_Decoder_Seq2Seq_Practical.ipynb`)**  
   Move into PyTorch with an LSTM Encoder–Decoder for English-to-Urdu translation. Focus on padding, special tokens, teacher forcing, and the bottleneck of compressing a whole sentence into one hidden state.
5. **Decoder-Only Transformer (`RomanPashtoGPT/`)**  
   Study `pashto_gpt/model.py` to see causal self-attention, residual connections, Pre-LN blocks, and autoregressive sampling, then run `app.py` to experiment with prompt phrasing and temperature.

---

## Future Development Roadmap

The following items are **planned improvements only** and are **not implemented** in the repository yet:

- **Tokenization from scratch** — Character, word, and subword (e.g., BPE) tokenizer experiments.
- **Embedding visualizer** — 2D/3D projection plots (PCA / t-SNE / UMAP) for inspecting learned Word2Vec embeddings.
- **Standalone attention mechanism lesson** — Isolated walkthrough of scaled dot-product and multi-head causal attention with attention-weight plots.
- **Transformer architecture from scratch** — Minimal annotated script implementing attention, positional encoding, and feed-forward blocks without relying on fused kernels.
- **Automated unit tests & documentation improvements** — `pytest` tests for the Python scripts (probability sums, similarity edge cases, checkpoint loading), and fixing minor reporting details (such as making the confusion matrix dimension in `evaluate.py`'s Markdown template dynamic rather than hardcoded to `63x63`).

---

## Contributing

Contributions, corrections, and learning improvements are welcome:

1. **Report issues:** Open an issue on GitHub with the file name, Python/package versions, command executed, and error traceback.
2. **Suggest improvements:** Use issues to propose clearer explanations, bug fixes, or items from the roadmap.
3. **Submit a pull request:**
   - Fork the repository and create a descriptive branch.
   - Keep changes focused and verify that affected scripts run cleanly.
   - Do not commit large raw datasets, virtual environments, or unverified metrics.
   - Open a pull request explaining what changed and how you tested it.

---

## License

No `LICENSE` file is currently present in this repository. All rights remain with the repository owner until an explicit license is added.
