"""Evaluate a checkpoint: validation loss/perplexity, accuracy, and confusion matrix.

For a character-level language model the model predicts the next character, so
"accuracy" is top-1 next-character accuracy and the confusion matrix compares
true next characters against predicted (argmax) characters on the validation set.

Usage:
    python evaluate.py
    python evaluate.py --ckpt checkpoints/pashto_gpt_old.pt --data first_file --outdir eval_old
"""

import argparse
import csv
import json
import math
import random
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
import numpy as np
import torch
import torch.nn.functional as F

from pashto_gpt import load_checkpoint
from pashto_gpt.config import (
    BLOCK_SIZE,
    DEFAULT_CHECKPOINT,
    EVAL_BATCH_SIZE as BATCH_SIZE,
    OUTPUTS_DIR,
    PROJECT_ROOT,
    SEED,
)
from pashto_gpt.data import find_excel_files, read_sentences


def build_val_text(data_scope: str) -> tuple[str, int, list[Path]]:
    files = find_excel_files()
    if data_scope == "first_file":
        files = files[:1]
    lines = read_sentences(files)
    random.Random(SEED).shuffle(lines)
    split = int(0.9 * len(lines))
    val_lines = lines[split:]
    return "\n".join(val_lines), len(val_lines), files


def display_char(c: str) -> str:
    if c == "\n":
        return "\\n"
    if c == " ":
        return "␣"
    return c


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt", default=str(DEFAULT_CHECKPOINT.relative_to(PROJECT_ROOT)))
    parser.add_argument("--data", choices=["all", "first_file"], default="all")
    parser.add_argument("--outdir", default="eval_new")
    args = parser.parse_args()

    torch.set_num_threads(max(1, torch.get_num_threads()))
    ckpt_path = Path(args.ckpt)
    if not ckpt_path.is_absolute():
        ckpt_path = PROJECT_ROOT / ckpt_path
    outdir = Path(args.outdir)
    if not outdir.is_absolute():
        outdir = OUTPUTS_DIR / outdir
    outdir.mkdir(parents=True, exist_ok=True)

    model, chars = load_checkpoint(ckpt_path)
    stoi = {c: i for i, c in enumerate(chars)}

    val_text, n_val_sentences, files = build_val_text(args.data)
    missing = sorted(set(val_text) - set(stoi))
    if missing:
        raise ValueError(f"Validation contains characters outside checkpoint vocab: {missing}")
    ids = torch.tensor([stoi[c] for c in val_text], dtype=torch.long)

    n_chunks = (len(ids) - 1) // BLOCK_SIZE
    x = torch.stack(
        [ids[i * BLOCK_SIZE : (i + 1) * BLOCK_SIZE] for i in range(n_chunks)]
    )
    y = torch.stack(
        [ids[i * BLOCK_SIZE + 1 : (i + 1) * BLOCK_SIZE + 1] for i in range(n_chunks)]
    )

    true_labels = []
    pred_labels = []
    total_loss = 0.0
    total_count = 0
    top5_correct = 0

    with torch.no_grad():
        for i in range(0, n_chunks, BATCH_SIZE):
            xb = x[i : i + BATCH_SIZE]
            yb = y[i : i + BATCH_SIZE]
            logits = model(xb)
            flat_logits = logits.reshape(-1, len(chars))
            flat_y = yb.reshape(-1)
            total_loss += F.cross_entropy(flat_logits, flat_y, reduction="sum").item()
            total_count += flat_y.numel()
            preds = flat_logits.argmax(dim=-1)
            true_labels.append(flat_y)
            pred_labels.append(preds)
            top5 = flat_logits.topk(5, dim=-1).indices
            top5_correct += (top5 == flat_y[:, None]).any(dim=-1).sum().item()

    y_true = torch.cat(true_labels).numpy()
    y_pred = torch.cat(pred_labels).numpy()
    v = len(chars)
    cm = np.bincount(y_true * v + y_pred, minlength=v * v).reshape(v, v)

    val_loss = total_loss / total_count
    perplexity = math.exp(min(val_loss, 20))
    accuracy = float((y_true == y_pred).mean())
    top5_accuracy = top5_correct / total_count

    # Non-newline / non-space accuracy as extra diagnostics.
    mask_letters = ~np.isin(y_true, [stoi.get("\n", -1), stoi.get(" ", -1)])
    accuracy_no_space = float((y_true[mask_letters] == y_pred[mask_letters]).mean())

    # Per-class precision/recall/F1.
    support = cm.sum(axis=1)
    predicted = cm.sum(axis=0)
    diag = np.diag(cm)
    with np.errstate(divide="ignore", invalid="ignore"):
        precision = np.where(predicted > 0, diag / predicted, 0.0)
        recall = np.where(support > 0, diag / support, 0.0)
        f1 = np.where(
            precision + recall > 0,
            2 * precision * recall / (precision + recall),
            0.0,
        )
    active = support > 0
    macro_precision = float(precision[active].mean())
    macro_recall = float(recall[active].mean())
    macro_f1 = float(f1[active].mean())
    weighted_f1 = float((f1 * support).sum() / support.sum())

    rows = []
    for idx, ch in enumerate(chars):
        rows.append(
            {
                "char": display_char(ch),
                "code": ord(ch),
                "support": int(support[idx]),
                "precision": round(float(precision[idx]), 4),
                "recall": round(float(recall[idx]), 4),
                "f1": round(float(f1[idx]), 4),
            }
        )
    report_sorted = sorted(rows, key=lambda r: r["support"], reverse=True)

    with (outdir / "confusion_matrix.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        labels = [display_char(c) for c in chars]
        writer.writerow(["true \\ predicted", *labels])
        for idx in range(v):
            writer.writerow([labels[idx], *cm[idx].tolist()])

    with (outdir / "classification_report.csv").open(
        "w", newline="", encoding="utf-8"
    ) as f:
        writer = csv.DictWriter(
            f, fieldnames=["char", "code", "support", "precision", "recall", "f1"]
        )
        writer.writeheader()
        writer.writerows(report_sorted)

    # Most common non-diagonal confusions.
    off = cm.copy()
    np.fill_diagonal(off, 0)
    flat_off = np.dstack(np.unravel_index(np.argsort(off.ravel())[::-1], off.shape))[0]
    top_confusions = []
    for true_i, pred_i in flat_off[:20]:
        if off[true_i, pred_i] == 0:
            break
        top_confusions.append(
            {
                "true": display_char(chars[true_i]),
                "predicted": display_char(chars[pred_i]),
                "count": int(off[true_i, pred_i]),
            }
        )

    metrics = {
        "checkpoint": ckpt_path.name,
        "data_files": [p.name for p in files],
        "val_sentences": n_val_sentences,
        "val_characters": len(ids),
        "evaluated_next_char_positions": int(total_count),
        "vocab_size": v,
        "val_loss": round(val_loss, 4),
        "val_perplexity": round(perplexity, 3),
        "top1_accuracy": round(accuracy, 4),
        "top5_accuracy": round(top5_accuracy, 4),
        "accuracy_excluding_space_and_newline": round(accuracy_no_space, 4),
        "macro_precision": round(macro_precision, 4),
        "macro_recall": round(macro_recall, 4),
        "macro_f1": round(macro_f1, 4),
        "weighted_f1": round(weighted_f1, 4),
        "most_common_confusions": top_confusions,
    }
    (outdir / "metrics.json").write_text(
        json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    # Heatmap (log color scale so off-diagonal errors are visible).
    labels = [display_char(c) for c in chars]
    masked = np.ma.masked_where(cm == 0, cm)
    fig, ax = plt.subplots(figsize=(20, 18))
    im = ax.imshow(masked, cmap="viridis", norm=LogNorm(vmin=1, vmax=cm.max()))
    ax.set_xticks(range(v))
    ax.set_yticks(range(v))
    ax.set_xticklabels(labels, rotation=90, fontsize=7)
    ax.set_yticklabels(labels, fontsize=7)
    ax.set_xlabel("Predicted next character")
    ax.set_ylabel("True next character")
    ax.set_title(
        f"Confusion matrix - {ckpt_path.name} (val accuracy {accuracy*100:.2f}%, "
        f"{total_count:,} positions, log scale)"
    )
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="Count (log scale)")
    fig.tight_layout()
    fig.savefig(outdir / "confusion_matrix.png", dpi=150)
    plt.close(fig)

    # Compact Markdown summary.
    lines_md = [
        f"# Evaluation - {ckpt_path.name}",
        "",
        f"- Data files: {', '.join(p.name for p in files)}",
        f"- Validation sentences: {n_val_sentences}",
        f"- Validation characters: {len(ids):,}",
        f"- Next-character positions evaluated: {total_count:,}",
        f"- Vocabulary size: {v}",
        f"- Validation loss: {val_loss:.4f}",
        f"- Validation perplexity: {perplexity:.2f}",
        f"- Top-1 accuracy: {accuracy*100:.2f}%",
        f"- Top-5 accuracy: {top5_accuracy*100:.2f}%",
        f"- Accuracy excluding space/newline: {accuracy_no_space*100:.2f}%",
        f"- Macro precision / recall / F1: {macro_precision:.3f} / {macro_recall:.3f} / {macro_f1:.3f}",
        f"- Weighted F1: {weighted_f1:.3f}",
        "",
        "## Confusion matrix",
        "",
        "![Confusion matrix](confusion_matrix.png)",
        "",
        "Full 63x63 counts are in `confusion_matrix.csv`.",
        "",
        "## Top 15 most frequent confusions (true -> predicted)",
        "",
        "| True | Predicted | Count |",
        "|---|---|---:|",
    ]
    for item in top_confusions[:15]:
        lines_md.append(f"| `{item['true']}` | `{item['predicted']}` | {item['count']} |")
    lines_md += [
        "",
        "## Per-class metrics (20 most frequent characters)",
        "",
        "| Char | Support | Precision | Recall | F1 |",
        "|---|---:|---:|---:|---:|",
    ]
    for row in report_sorted[:20]:
        lines_md.append(
            f"| `{row['char']}` | {row['support']} | {row['precision']:.3f} | "
            f"{row['recall']:.3f} | {row['f1']:.3f} |"
        )
    (outdir / "evaluation_report.md").write_text(
        "\n".join(lines_md) + "\n", encoding="utf-8"
    )

    print(f"Checkpoint: {ckpt_path.name}")
    print(f"Validation: {n_val_sentences} sentences, {len(ids):,} characters, {total_count:,} positions")
    print(f"Loss: {val_loss:.4f} | Perplexity: {perplexity:.2f}")
    print(f"Top-1 accuracy: {accuracy*100:.2f}%")
    print(f"Top-5 accuracy: {top5_accuracy*100:.2f}%")
    print(f"Accuracy excluding space/newline: {accuracy_no_space*100:.2f}%")
    print(f"Macro precision/recall/F1: {macro_precision:.3f} / {macro_recall:.3f} / {macro_f1:.3f}")
    print(f"Weighted F1: {weighted_f1:.3f}")
    print("\nTop 15 confusions (true -> predicted: count):")
    for item in top_confusions[:15]:
        print(f"  '{item['true']}' -> '{item['predicted']}': {item['count']}")
    print("\n20 most frequent characters (support, precision, recall, F1):")
    for row in report_sorted[:20]:
        print(
            f"  '{row['char']}': support={row['support']:4d} "
            f"prec={row['precision']:.3f} rec={row['recall']:.3f} f1={row['f1']:.3f}"
        )
    print(f"\nSaved: {outdir / 'evaluation_report.md'}")
    print(f"Saved: {outdir / 'confusion_matrix.png'}")
    print(f"Saved: {outdir / 'confusion_matrix.csv'}")
    print(f"Saved: {outdir / 'classification_report.csv'}")
    print(f"Saved: {outdir / 'metrics.json'}")


if __name__ == "__main__":
    main()
