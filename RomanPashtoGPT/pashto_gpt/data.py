"""Load Roman Pashto Excel data, clean sentences and split the dataset."""

import random
from pathlib import Path

import pandas as pd

from .config import COLUMN, PROJECT_ROOT, SEED

IGNORED_DIRS = {".venv", ".git", "__pycache__", ".ipynb_checkpoints"}


def find_excel_files() -> list[Path]:
    files = sorted(
        path
        for path in PROJECT_ROOT.rglob("*.xlsx")
        if not path.name.startswith("~$")
        and not IGNORED_DIRS.intersection(path.parts)
    )
    if not files:
        raise FileNotFoundError(
            f"No .xlsx files found under {PROJECT_ROOT}. "
            "Put the Serial *.xlsx files in a data/ folder."
        )
    return files


def read_sentences(files: list[Path]) -> list[str]:
    frames = []
    for path in files:
        frame = pd.read_excel(path, sheet_name="Sheet1")
        if COLUMN not in frame.columns:
            raise ValueError(f"{path} has no {COLUMN!r} column: {list(frame.columns)}")
        frames.append(frame[[COLUMN]])

    df = pd.concat(frames, ignore_index=True)
    lines = df[COLUMN].dropna().astype(str).str.lower().str.split().str.join(" ")
    return [line for line in lines.drop_duplicates() if line]


def load_lines() -> tuple[list[str], list[Path]]:
    files = find_excel_files()
    return read_sentences(files), files


def split_lines(
    lines: list[str], train_ratio: float = 0.9, seed: int = SEED
) -> tuple[list[str], list[str]]:
    shuffled = list(lines)
    random.Random(seed).shuffle(shuffled)
    split = int(train_ratio * len(shuffled))
    return shuffled[:split], shuffled[split:]


def build_vocab(*texts: str) -> list[str]:
    return sorted(set("".join(texts)))


def encode_text(text: str, stoi: dict[str, int]) -> list[int]:
    return [stoi[char] for char in text]


def decode_ids(ids: list[int], chars: list[str]) -> str:
    return "".join(chars[i] for i in ids)
