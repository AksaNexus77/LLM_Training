"""Train the small character-level Roman Pashto GPT on all local Excel files."""

import json
import math
import os
import random
import time

import torch
import torch.nn.functional as F

from .config import (
    BATCH_SIZE,
    BLOCK_SIZE,
    DEFAULT_CHECKPOINT,
    EVAL_BATCH_SIZE,
    EVAL_EVERY,
    LR,
    MAX_STEPS,
    PATIENCE_EVALS,
    PROJECT_ROOT,
    SEED,
    TRAINING_HISTORY_PATH,
)
from .data import build_vocab, encode_text, load_lines, split_lines
from .generation import generate
from .model import GPT, load_checkpoint, save_checkpoint


def log(*args) -> None:
    print(*args, flush=True)


def get_batch(data: dict[str, torch.Tensor], device: str):
    d = data["train"]
    ix = torch.randint(len(d) - BLOCK_SIZE, (BATCH_SIZE,))
    x = torch.stack([d[i : i + BLOCK_SIZE] for i in ix])
    y = torch.stack([d[i + 1 : i + BLOCK_SIZE + 1] for i in ix])
    return x.to(device), y.to(device)


def main() -> None:
    random.seed(SEED)
    torch.manual_seed(SEED)
    torch.set_num_threads(max(1, os.cpu_count() or 1))
    device = "cuda" if torch.cuda.is_available() else "cpu"

    lines, excel_files = load_lines()
    train_lines, val_lines = split_lines(lines)
    train_text = "\n".join(train_lines)
    val_text = "\n".join(val_lines)

    log(f"device: {device} | threads: {torch.get_num_threads()} | torch {torch.__version__}")
    for path in excel_files:
        log(f"data file: {path.relative_to(PROJECT_ROOT)}")
    log(f"{len(lines)} unique sentences ({len(train_lines)} train / {len(val_lines)} val)")
    log(f"{len(train_text):,} train characters, {len(val_text):,} val characters")

    chars = build_vocab(train_text, val_text)
    stoi = {char: index for index, char in enumerate(chars)}
    data = {
        "train": torch.tensor(encode_text(train_text, stoi)),
        "val": torch.tensor(encode_text(val_text, stoi)),
    }
    log(f"vocabulary size: {len(chars)}")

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
            xb = val_x[i : i + EVAL_BATCH_SIZE].to(device)
            yb = val_y[i : i + EVAL_BATCH_SIZE].to(device)
            logits = model(xb)
            total += F.cross_entropy(
                logits.flatten(0, 1), yb.flatten(), reduction="sum"
            ).item()
            count += yb.numel()
        model.train()
        return total / count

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
                save_checkpoint(model, chars, DEFAULT_CHECKPOINT)
                log(
                    f"  saved best checkpoint -> {DEFAULT_CHECKPOINT.name} "
                    f"(val {best:.4f})"
                )
            else:
                evals_since_best += 1
                if evals_since_best >= PATIENCE_EVALS:
                    log(f"early stopping: no improvement for {PATIENCE_EVALS} evals")
                    break

        if step == MAX_STEPS:
            break

        xb, yb = get_batch(data, device)
        loss = F.cross_entropy(model(xb).flatten(0, 1), yb.flatten())
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

        if step % 250 == 0:
            log(f"  train step {step}: batch loss {loss.item():.3f}")

    # Reload the best checkpoint for final generation samples.
    best_model, _ = load_checkpoint(DEFAULT_CHECKPOINT, device=device)
    log(
        f"best val loss: {best:.4f} | best perplexity: {math.exp(best):.2f} "
        f"| step {best_step}"
    )
    for prompt in ("za ", "da ", "haga "):
        log(f"--- sample prompt: {prompt!r} ---")
        log(generate(best_model, chars, prompt, length=200, temperature=0.8))

    TRAINING_HISTORY_PATH.parent.mkdir(parents=True, exist_ok=True)
    TRAINING_HISTORY_PATH.write_text(
        json.dumps(
            {
                "sentences": len(lines),
                "train_sentences": len(train_lines),
                "val_sentences": len(val_lines),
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
    log(f"history written to {TRAINING_HISTORY_PATH.relative_to(PROJECT_ROOT)}")
