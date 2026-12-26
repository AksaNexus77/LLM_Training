# N-Gram Language Model Playground

An interactive, browser-based educational tool for exploring **Bigram (N=2)**, **Trigram (N=3)**, **4-Gram (N=4)**, and **5-Gram (N=5)** statistical language models.

It runs entirely in the browser using **HTML5**, **CSS3**, and **Vanilla JavaScript (ES6 modules)**—with no frameworks, no backend server, and no external runtime dependencies.

---

## Features

- **Training Corpus Editor:** Enter custom text, switch between three built-in example corpora (including the exact 7-sentence corpus from [`../03_N_Gram.py`](../03_N_Gram.py)), clear input, and inspect live word, sentence, vocabulary, and average sentence-length counts.
- **N-Gram Model Selector (N=2 to N=5):** Visualizes the active context window (`N − 1` tokens predicting 1 next token) and displays training statistics (`unique N-grams`, `total N-gram events`, `observed contexts`, and `sentences used / skipped`).
- **Probability Explorer:** Enter any context phrase (or click an observed-context chip) to see candidate next words sorted highest-to-lowest with counts, visual probability bars, exact `Count(context, next) / Count(context)` formulas, and a live `ΣP = 1.0000` check.
- **Text Generation:** Sample continuations using weighted probabilities, choose `1–50` words, regenerate samples, reset output, and inspect a step-by-step sampling trace. Stops explicitly when an **unseen context** is reached rather than inventing random words.
- **Compare N-Gram Models:** Compare Bigram through 5-Gram side by side on the same probe phrase to see how context length changes coverage, candidate counts, probabilities, and sparsity.
- **Educational Guide:** Covers N-grams, Bigrams, Trigrams, context windows, probability calculation, data sparsity (with a live table computed from your current corpus), and the unseen-context problem.
- **Accessible Light & Dark Themes:** Keyboard-accessible controls, responsive mobile navigation, and persisted light/dark theme toggle.

---

## How It Works

### 1. Tokenization & Sentence Boundaries (`js/tokenizer.js`)

Input text is lowercased and split into separate sentences on **line breaks** and **sentence-ending punctuation** (`.`, `!`, `?`). Punctuation inside sentences is stripped while preserving internal apostrophes and hyphens (e.g., `king's`, `well-known`). Short sentences (even 1 word) are kept in corpus statistics and transparently reported as skipped when shorter than `N`.

### 2. N-Gram Frequency Counting (`js/ngram.js`)

Each sentence is processed independently so sequences never cross sentence boundaries. For a given model order `N`:

- Every contiguous window of `N` tokens forms a `(context, nextWord)` observation.
- `context` is the previous `N − 1` tokens.
- Counts are stored in a `Map<contextKey, Map<nextWord, count>>`.
- `Count(context)` tracks how often that context appeared **before another word** within a sentence.

### 3. Conditional Probability Calculation (`js/probability.js`)

For any observed context:

```text
P(next word | context) = Count(context, next word) / Count(context)
```

Candidates are sorted from highest probability to lowest (with alphabetical tie-breaking). For every observed context, the probabilities sum to `1.0` (verified within `1e-9` floating-point tolerance).

If the user enters:
- **Fewer than `N − 1` words:** returns a clear `too_short` message.
- **More than `N − 1` words:** uses the last `N − 1` words and shows which prefix tokens were ignored.
- **An unseen context:** reports `Count(context) = 0` (`undefined`) instead of guessing.

### 4. Text Generation (`js/generator.js`)

At each step, the generator slices the last `N − 1` tokens, looks up the exact probability distribution, and performs weighted random sampling. If the context is unseen (for instance, at a sentence-ending dead end or an unknown prompt), generation stops immediately and reports the exact unseen context.

---

## Project Structure

```text
playground/
├── index.html          # Semantic HTML5 layout and educational guide
├── css/
│   └── style.css       # Responsive styling with light/dark CSS variables
├── js/
│   ├── corpora.js      # Built-in sample corpora (including 03_N_Gram.py)
│   ├── tokenizer.js    # Normalization, sentence splitting, corpus stats
│   ├── ngram.js        # Sentence-safe N-gram count tables (N=2..5)
│   ├── probability.js  # Probability distributions and model comparison
│   ├── generator.js    # Weighted sampling and unseen-context handling
│   └── app.js          # UI state, theme toggle, safe DOM rendering
├── tests/
│   └── ngram.test.mjs  # Zero-dependency Node.js unit test suite
└── README.md
```

---

## Running Locally

Because the playground uses standard ES6 modules (`<script type="module">`), modern browsers require serving the files over HTTP rather than opening `index.html` directly via `file://` (which triggers CORS restrictions on local ES module imports).

From the repository root:

```powershell
python -m http.server 8000
```

Then open:

```text
http://localhost:8000/playground/
```

Press `Ctrl + C` in the terminal to stop the server.

### Running Automated Tests

Requires Node.js (uses only built-in `node:test` and `node:assert`):

```powershell
node --test playground/tests/ngram.test.mjs
```

---

## Deploying with GitHub Pages

All asset paths (`css/style.css`, `js/app.js`) are relative, and no server-side code is required, so the playground works directly on GitHub Pages.

1. Push the repository changes to GitHub.
2. In your repository on GitHub, open **Settings → Pages**.
3. Under **Build and deployment**, select:
   - **Source:** `Deploy from a branch`
   - **Branch:** `main`
   - **Folder:** `/ (root)`
4. Click **Save** and wait for the deployment workflow to finish.
5. Open the playground at:

```text
https://aksanexus77.github.io/LLM_Training/playground/
```

*(Deploy only when you are ready; repository settings are not changed automatically.)*

---

## Known Limitations

- **No smoothing or backoff:** Unseen contexts are reported explicitly and halt generation. Laplace/Kneser-Ney smoothing and backoff to smaller `N` are not implemented.
- **No explicit `<BOS>` / `<EOS>` markers:** Generation starts from user-supplied words (`>= N − 1`) and stops when hitting a dead end or the requested word limit.
- **Punctuation stripping:** Word-level normalization removes commas and quotation marks; sentence-ending punctuation splits sentences rather than acting as separate tokens.
- **Generation length limit:** Capped at `1–50` words per run to keep step-by-step traces readable.
- **Client-side memory:** Built for educational corpora; very large multi-megabyte corpora will increase browser memory usage and count-table build time.
