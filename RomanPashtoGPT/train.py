"""Train the small character-level Roman Pashto GPT on all local Excel files.

The resulting checkpoint (`pashto_gpt.pt`) is compatible with `app.py`:
it stores {"model": state_dict, "chars": [...]} using the same architecture
(block_size=128, n_layer=4, n_head=4, n_embd=128).

Training uses a fused causal self-attention (SDPA) implementation, which is
much faster on CPU than nn.MultiheadAttention, and converts the weights to
the app's state_dict layout when saving.
"""

import json
import math
import os
import random
import time
from pathlib import Path

import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

SEED = 42
BLOCK_SIZE = 128
BATCH_SIZE = 32
N_LAYER = 4
N_HEAD = 4
N_EMBD = 128
DROPOUT = 0.2
LR = 3e-4
MAX_STEPS = 3000
EVAL_EVERY = 250
EVAL_BATCH_SIZE = 32
PATIENCE_EVALS = 6
COL = "Transliteration"

BASE_DIR = Path(__file__).resolve().parent
OUT_PATH = BASE_DIR / "pashto_gpt.pt"
HISTORY_PATH = BASE_DIR / "training_history.json"

random.seed(SEED)
torch.manual_seed(SEED)
torch.set_num_threads(max(1, os.cpu_count() or 1))
device = "cuda" if torch.cuda.is_available() else "cpu"


def log(*args):
    print(*args, flush=True)


def load_lines() -> tuple[list[str], list[Path]]:
    files = sorted(
        p
        for p in BASE_DIR.rglob("*.xlsx")
        if ".venv" not in p.parts and not p.name.startswith("~$")
    )
    if not files:
        raise FileNotFoundError(f"No .xlsx files found under {BASE_DIR}")

    frames = []
    for path in files:
        df = pd.read_excel(path, sheet_name="Sheet1")
        if COL not in df.columns:
            raise ValueError(f"{path} has no {COL!r} column: {list(df.columns)}")
        frames.append(df[[COL]])
    df = pd.concat(frames, ignore_index=True)

    lines = df[COL].dropna().astype(str).str.lower().str.split().str.join(" ")
    lines = [s for s in lines.drop_duplicates() if s]
    return lines, files


lines, excel_files = load_lines()
random.shuffle(lines)
split = int(0.9 * len(lines))
train_text = "\n".join(lines[:split])
val_text = "\n".join(lines[split:])

log(f"device: {device} | threads: {torch.get_num_threads()} | torch {torch.__version__}")
for path in excel_files:
    log(f"data file: {path.relative_to(BASE_DIR)}")
log(f"{len(lines)} unique sentences ({split} train / {len(lines) - split} val)")
log(f"{len(train_text):,} train characters, {len(val_text):,} val characters")

chars = sorted(set(train_text + val_text))
stoi = {c: i for i, c in enumerate(chars)}
encode = lambda s: [stoi[c] for c in s]  # noqa: E731
decode = lambda ids: "".join(chars[i] for i in ids)  # noqa: E731
data = {
    "train": torch.tensor(encode(train_text)),
    "val": torch.tensor(encode(val_text)),
}
log(f"vocabulary size: {len(chars)}")


def get_batch(split_name: str):
    d = data[split_name]
    ix = torch.randint(len(d) - BLOCK_SIZE, (BATCH_SIZE,))
    x = torch.stack([d[i : i + BLOCK_SIZE] for i in ix])
    y = torch.stack([d[i + 1 : i + BLOCK_SIZE + 1] for i in ix])
    return x.to(device), y.to(device)


class CausalSelfAttention(nn.Module):
    def __init__(self):
        super().__init__()
        self.qkv = nn.Linear(N_EMBD, 3 * N_EMBD)
        self.proj = nn.Linear(N_EMBD, N_EMBD)
        self.dropout = nn.Dropout(DROPOUT)
        # Match nn.MultiheadAttention's initialization.
        nn.init.xavier_uniform_(self.qkv.weight)
        nn.init.zeros_(self.qkv.bias)

    def forward(self, x):
        b, t, c = x.shape
        q, k, v = self.qkv(x).split(c, dim=-1)
        q = q.view(b, t, N_HEAD, c // N_HEAD).transpose(1, 2)
        k = k.view(b, t, N_HEAD, c // N_HEAD).transpose(1, 2)
        v = v.view(b, t, N_HEAD, c // N_HEAD).transpose(1, 2)
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        y = y.transpose(1, 2).contiguous().view(b, t, c)
        return self.dropout(self.proj(y))


class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.ln1 = nn.LayerNorm(N_EMBD)
        self.ln2 = nn.LayerNorm(N_EMBD)
        self.attn = CausalSelfAttention()
        self.mlp = nn.Sequential(
            nn.Linear(N_EMBD, 4 * N_EMBD),
            nn.GELU(),
            nn.Linear(4 * N_EMBD, N_EMBD),
            nn.Dropout(DROPOUT),
        )

    def forward(self, x):
        x = x + self.attn(self.ln1(x))
        return x + self.mlp(self.ln2(x))


class GPT(nn.Module):
    def __init__(self, vocab_size: int):
        super().__init__()
        self.tok = nn.Embedding(vocab_size, N_EMBD)
        self.pos = nn.Embedding(BLOCK_SIZE, N_EMBD)
        nn.init.normal_(self.tok.weight, std=0.02)
        nn.init.normal_(self.pos.weight, std=0.02)
        self.blocks = nn.Sequential(*[Block() for _ in range(N_LAYER)])
        self.ln = nn.LayerNorm(N_EMBD)
        self.head = nn.Linear(N_EMBD, vocab_size)

    def forward(self, idx):
        positions = torch.arange(idx.size(1), device=idx.device)
        x = self.tok(idx) + self.pos(positions)
        return self.head(self.ln(self.blocks(x)))


def app_state_dict(model: GPT) -> dict[str, torch.Tensor]:
    """Convert fast attention parameter names to app.py's nn.MultiheadAttention layout."""
    out: dict[str, torch.Tensor] = {}
    for key, value in model.state_dict().items():
        if key.endswith("attn.qkv.weight"):
            new_key = key[: -len("qkv.weight")] + "in_proj_weight"
        elif key.endswith("attn.qkv.bias"):
            new_key = key[: -len("qkv.bias")] + "in_proj_bias"
        elif key.endswith("attn.proj.weight"):
            new_key = key[: -len("proj.weight")] + "out_proj.weight"
        elif key.endswith("attn.proj.bias"):
            new_key = key[: -len("proj.bias")] + "out_proj.bias"
        else:
            new_key = key
        out[new_key] = value.detach().cpu().clone()
    return out


model = GPT(len(chars)).to(device)
log(f"parameters: {sum(p.numel() for p in model.parameters()):,}")

# Deterministic full-validation loss on non-overlapping chunks.
val_ids = data["val"]
n_val_chunks = max(1, (len(val_ids) - 1) // BLOCK_SIZE)
val_x = torch.stack(
    [val_ids[i * BLOCK_SIZE : (i + 1) * BLOCK_SIZE] for i in range(n_val_chunks)]
)
val_y = torch.stack(
    [val_ids[i * BLOCK_SIZE + 1 : (i + 1) * BLOCK_SIZE + 1] for i in range(n_val_chunks)]
)


@torch.no_grad()
def evaluate_val() -> float:
    model.eval()
    total = 0.0
    count = 0
    for i in range(0, n_val_chunks, EVAL_BATCH_SIZE):
        xb = val_x[i : i + EVAL_BATCH_SIZE]
        yb = val_y[i : i + EVAL_BATCH_SIZE]
        logits = model(xb)
        total += F.cross_entropy(logits.flatten(0, 1), yb.flatten(), reduction="sum").item()
        count += yb.numel()
    model.train()
    return total / count


@torch.no_grad()
def generate(prompt: str, length: int = 200, temperature: float = 0.8) -> str:
    model.eval()
    ids = torch.tensor(
        [[stoi[c] for c in prompt.lower() if c in stoi] or [stoi.get("\n", 0)]],
        device=device,
    )
    for _ in range(length):
        probs = F.softmax(model(ids[:, -BLOCK_SIZE:])[:, -1] / temperature, dim=-1)
        ids = torch.cat([ids, torch.multinomial(probs, 1)], dim=1)
    model.train()
    return decode(ids[0].tolist())


def save_checkpoint(path: Path):
    payload = {"model": app_state_dict(model), "chars": chars}
    torch.save(payload, path)


opt = torch.optim.AdamW(model.parameters(), lr=LR)
history = []
best = float("inf")
best_step = 0
evals_since_best = 0
start = time.time()
model.train()

for step in range(MAX_STEPS + 1):
    if step % EVAL_EVERY == 0:
        val_loss = evaluate_val()
        elapsed = time.time() - start
        ppl = math.exp(min(val_loss, 20))
        history.append(
            {
                "step": step,
                "val_loss": round(val_loss, 4),
                "val_perplexity": round(ppl, 3),
                "elapsed_sec": round(elapsed, 1),
            }
        )
        log(f"step {step:4d}: val {val_loss:.3f}, ppl {ppl:.2f} ({elapsed:.0f}s)")
        if val_loss < best:
            best = val_loss
            best_step = step
            evals_since_best = 0
            save_checkpoint(OUT_PATH)
            log(f"  saved best checkpoint -> {OUT_PATH.name} (val {best:.4f})")
        else:
            evals_since_best += 1
            if evals_since_best >= PATIENCE_EVALS:
                log(f"early stopping: no improvement for {PATIENCE_EVALS} evals")
                break

    if step == MAX_STEPS:
        break

    xb, yb = get_batch("train")
    loss = F.cross_entropy(model(xb).flatten(0, 1), yb.flatten())
    opt.zero_grad(set_to_none=True)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    opt.step()

    if step % 250 == 0:
        log(f"  train step {step}: batch loss {loss.item():.3f}")

# Reload the best exported checkpoint for final generation samples.
best_ckpt = torch.load(OUT_PATH, map_location="cpu", weights_only=True)
log(f"best val loss: {best:.4f} | best perplexity: {math.exp(best):.2f} | step {best_step}")

# Restore best weights into the training model via the app layout conversion inverse.
def load_app_state_into_model(state: dict[str, torch.Tensor]):
    mapped: dict[str, torch.Tensor] = {}
    for key, value in state.items():
        if key.endswith("attn.in_proj_weight"):
            new_key = key[: -len("in_proj_weight")] + "qkv.weight"
        elif key.endswith("attn.in_proj_bias"):
            new_key = key[: -len("in_proj_bias")] + "qkv.bias"
        elif key.endswith("attn.out_proj.weight"):
            new_key = key[: -len("out_proj.weight")] + "proj.weight"
        elif key.endswith("attn.out_proj.bias"):
            new_key = key[: -len("out_proj.bias")] + "proj.bias"
        else:
            new_key = key
        mapped[new_key] = value
    model.load_state_dict(mapped, strict=True)


load_app_state_into_model(best_ckpt["model"])
for prompt in ("za ", "da ", "haga "):
    log(f"--- sample prompt: {prompt!r} ---")
    log(generate(prompt, length=200, temperature=0.8))

HISTORY_PATH.write_text(
    json.dumps(
        {
            "sentences": len(lines),
            "train_sentences": split,
            "val_sentences": len(lines) - split,
            "train_characters": len(train_text),
            "vocab_size": len(chars),
            "parameters": sum(p.numel() for p in model.parameters()),
            "best_step": best_step,
            "best_val_loss": round(best, 4),
            "best_val_perplexity": round(math.exp(best), 3),
            "history": history,
        },
        indent=2,
    ),
    encoding="utf-8",
)
log(f"history written to {HISTORY_PATH.name}")
